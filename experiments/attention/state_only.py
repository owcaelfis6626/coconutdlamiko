"""Single-device state-only training for the delayed-comparison benchmark.

Mirrors run.py with state_only=True: the runner uses all latent steps
from epoch one, discards the prefix KV cache, and decodes from the last
continuous thought with positions restarting at zero.
"""

import argparse
import json
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from coconut import Coconut


def rows(path, count, seed, tokenizer, latent):
    data = json.loads(Path(path).read_text())
    rng = random.Random(seed)
    rng.shuffle(data)
    data = data[:count]
    start, thought, end = latent
    out = []
    for row in data:
        graph = tokenizer.encode(row["question"] + "\n") + [start, thought, thought, end]
        query = tokenizer.encode("### " + row["query"], add_special_tokens=False)
        answer_text = row["answer"][len(row["query"]):].strip()
        answer = tokenizer.encode(" " + answer_text, add_special_tokens=False)
        out.append(dict(graph=graph, query=query, answer=answer, case=row.get("case_type", "all")))
    return out


def pack(batch, device, tokenizer, pad_id):
    """Align the two thought positions as in MyCollator."""
    offset = max(len(r["graph"]) for r in batch)
    ids, labels, masks = [], [], []
    for row in batch:
        prompt = row["graph"] + row["query"]
        target = row["answer"] + [tokenizer.eos_token_id]
        lead = offset - len(row["graph"])
        ids.append([pad_id] * lead + prompt + target)
        labels.append([-100] * (lead + len(prompt)) + target)
        masks.append([0] * lead + [1] * (len(prompt) + len(target)))
    size = max(map(len, ids))
    for x, y, m in zip(ids, labels, masks):
        p = size - len(x)
        x.extend([pad_id] * p)
        y.extend([-100] * p)
        m.extend([0] * p)
    x, m, y = (torch.tensor(t, device=device) for t in (ids, masks, labels))
    return x, m, y, (m.long().cumsum(1) - 1).clamp_min(0)


@torch.no_grad()
def evaluate(net, data, device, tokenizer):
    net.eval()
    hits = {}
    totals = {}
    for row in data:
        x = torch.tensor([row["graph"] + row["query"]], device=device)
        out = net.generate(x, torch.ones_like(x), max_new_tokens=16)
        seq = out[0].tolist()
        text = tokenizer.decode(seq[x.shape[1]:], skip_special_tokens=True).strip()
        gold = tokenizer.decode(row["answer"], skip_special_tokens=True).strip()
        hit = text == gold
        hits[row["case"]] = hits.get(row["case"], 0) + hit
        totals[row["case"]] = totals.get(row["case"], 0) + 1
    return {k: [hits[k], totals[k]] for k in sorted(totals)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path.home() / ".cache/coconut-interchange/models/31m")
    parser.add_argument("--data", type=Path, default=Path("data/weighted_paths/b4"))
    parser.add_argument("--modes", nargs="+",
                        default=("plain", "hadamard", "additive_keyed", "hadamard_keyed"))
    parser.add_argument("--train", type=int, default=6000)
    parser.add_argument("--val", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seeds", nargs="+", type=int, default=(4510, 4511, 4512))
    parser.add_argument("--usage-weight", type=float, default=0.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    markers = ["<|start-latent|>", "<|latent|>", "<|end-latent|>"]
    tokenizer.add_tokens(markers)
    latent = tokenizer.convert_tokens_to_ids(markers)
    pad_id = tokenizer.eos_token_id
    train_rows = rows(args.data / "train.json", args.train, 741903, tokenizer, latent)
    val_rows = rows(args.data / "val.json", args.val, 99, tokenizer, latent)
    report = dict(model=str(args.model), train=len(train_rows), val=len(val_rows),
                  epochs=args.epochs, batch=args.batch, usage_weight=args.usage_weight, arms={})
    torch.set_float32_matmul_precision("high")
    for mode in args.modes:
        for seed in args.seeds:
            tag = f"{mode}/{seed}"
            torch.manual_seed(seed)
            lm = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True,
                                                      attn_implementation="sdpa")
            lm.resize_token_embeddings(len(tokenizer))
            net = Coconut(lm.float(), latent[1], latent[0], latent[2], pad_id,
                          binding=mode if mode != "plain" else None, state_only=True,
                          hadamard_usage_weight=args.usage_weight).to(device)
            optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01)
            order = list(range(len(train_rows)))
            history = []
            for epoch in range(args.epochs):
                net.train()
                random.Random(seed * 100 + epoch).shuffle(order)
                total = count = 0
                for start in range(0, len(order), args.batch):
                    chunk = [train_rows[i] for i in order[start:start + args.batch]]
                    x, m, y, p = pack(chunk, device, tokenizer, pad_id)
                    optimizer.zero_grad(set_to_none=True)
                    loss = net(x, m, y, p).loss
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    optimizer.step()
                    total += loss.detach().item() * len(chunk)
                    count += len(chunk)
                score = evaluate(net, val_rows, device, tokenizer)
                accuracy = sum(v[0] for v in score.values()) / sum(v[1] for v in score.values())
                history.append(dict(train_loss=total / count, score=score, accuracy=accuracy))
                print(tag, epoch + 1, round(total / count, 4), round(accuracy, 4), flush=True)
                report["arms"][tag] = history
                args.output.write_text(json.dumps(report, indent=2) + "\n")
            del net, optimizer, lm


if __name__ == "__main__":
    main()
