"""Generate the delayed-query, two-hop weighted path datasets."""

import json
import random
from pathlib import Path


CITIES = (
    "Warszawa Kraków Gdańsk Wrocław Poznań Łódź Szczecin Lublin Białystok "
    "Katowice Gdynia Radom Toruń Kielce Rzeszów Olsztyn Opole Elbląg Płock "
    "Tarnów Kalisz Legnica Sopot Suwałki Siedlce Konin Leszno Zamość"
).split()
CASES = ("node_ctrl", "chg_ctrl", "trap_fin", "trap_mid")


def pair(city, amount):
    return f"({city}, {amount})"


def example(rng, branches, case, true_first):
    noise_count = rng.choice((2, 3))
    cities = rng.sample(CITIES, 2 * (branches + noise_count))
    mids = cities[:branches]
    ends = cities[branches : 2 * branches]
    noise = cities[2 * branches :]

    # Branch 0 supplies the true option. Its position in the text is randomized.
    while True:
        first = [rng.randrange(8) for _ in mids]
        second = [rng.randrange(8) for _ in mids]
        totals = [a + b for a, b in zip(first, second)]
        if len(set(totals)) != branches:
            continue
        if case == "trap_mid" and first[0] + second[1] in totals:
            continue
        break

    edges = list(zip(["Start"] * branches, mids, first)) + list(zip(mids, ends, second))
    edges.extend((a, b, rng.randrange(8)) for a, b in zip(noise[::2], noise[1::2]))
    rng.shuffle(edges)
    question = "Początek: Start. " + " ".join(
        f"{src} -> {dst} (+{weight} zł)." for src, dst, weight in edges
    )
    correct = pair(ends[0], totals[0])
    if case == "node_ctrl":
        false = pair(noise[1], totals[0])
    elif case == "chg_ctrl":
        amount = rng.choice(sorted(set(range(15)) - set(totals) - set(first)))
        false = pair(ends[1] if branches > 1 else ends[0], amount)
    elif case == "trap_fin":
        false = pair(ends[1], totals[0])
    else:
        false = pair(ends[1], first[0] + second[1])

    options = (correct, false) if true_first else (false, correct)
    query = f"Compare {options[0]} vs {options[1]} ->"
    steps = []
    for nodes, amounts in ((mids, first), (ends, totals)):
        states = [pair(node, amount) for node, amount in zip(nodes, amounts)]
        rng.shuffle(states)
        steps.append(" ".join(states))
    return {
        "question": question,
        "steps": steps,
        "query": query,
        "answer": f"{query} {correct}",
        "case_type": case,
    }


def main():
    root = Path(__file__).resolve().parents[1] / "data" / "weighted_paths"
    for branches in (1, 2, 4):
        rng = random.Random(20261207 + branches)
        cases = CASES[:2] if branches == 1 else CASES
        directory = root / f"b{branches}"
        directory.mkdir(parents=True, exist_ok=True)
        for split, size in (("train", 20000), ("val", 1000)):
            schedule = [(case, side) for case in cases for side in (True, False)]
            schedule *= size // len(schedule)
            rng.shuffle(schedule)
            rows = [example(rng, branches, case, side) for case, side in schedule]
            with (directory / f"{split}.json").open("w", encoding="utf-8") as out:
                out.write("[\n")
                out.write(",\n".join(json.dumps(row, ensure_ascii=False) for row in rows))
                out.write("\n]\n")


if __name__ == "__main__":
    main()
