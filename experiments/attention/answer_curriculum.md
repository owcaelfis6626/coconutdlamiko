# Learning bindings from answer labels

Pythia-31M reads the table, writes one Coconut thought and discards the
prefix cache. The delayed name arrives after the thought. Every evaluation
uses the unrestricted vocabulary argmax from the LM head. Each score counts
pairs for which the model answers both worlds correctly.

The one-hop task uses 13 source names and eight fares. The two-hop task adds
13 distinct intermediate names. Its prompt contains a source-to-intermediate
table followed by an independently shuffled intermediate-to-fare table.
Swapping two source assignments changes the answer while keeping the final
table fixed. Each evaluation uses four entries per table and 1,024 held-out
pairs. Training excludes both worlds in each pair under all record orderings.

All runs start from the same pretrained snapshot as the earlier recall study.
AdamW uses learning rates 0.0002 for the pretrained model and 0.002 for binding
parameters, gradient clipping at 1, and batches of 32 pairs. Each model trains
on one hop for 1,200 updates and then continues on two hops for 1,200 updates.
The curriculum uses 400 updates each at loads one, two and four. At load one
both worlds coincide. The fixed-load comparison uses four entries throughout.
The training stream uses seed 82375 and the one- and two-hop panels use 61391
and 61392. The paired training examples and smaller source vocabulary differ
from the earlier recall experiment.

Three objectives use the final fare label. The default applies cross-entropy
to each example's vocabulary logits. The paired objective also takes the
difference between the two worlds' logits and predicts each fare from the
difference with its corresponding sign. The slot objective gives each source
name a fixed group of eight state coordinates and applies fare cross-entropy
only to the queried group, after layer normalization, with weight five. This
supplies a layout prior. It uses the final thought on both tasks and also the
first attention output at the start marker on one hop. The two-hop model
receives only the final fare as its label.

Run from the repository root with the local Pythia-31M snapshot.

```sh
python -B -m experiments.attention.answer_curriculum --pythia ~/.cache/coconut-interchange/models/31m --modes first_bigram_hadamard first_bigram_additive plain hadamard
python -B -m experiments.attention.answer_curriculum --pythia ~/.cache/coconut-interchange/models/31m --modes first_bigram_hadamard --flat
python -B -m experiments.attention.answer_curriculum --pythia ~/.cache/coconut-interchange/models/31m --pair-loss
python -B -m experiments.attention.answer_curriculum --pythia ~/.cache/coconut-interchange/models/31m --slots
```

## Composing the one-hop model

The composition test runs immediately after one-hop training. Each graph
uses two distinct held-out four-entry tables. The first table's fares 0–7
identify intermediate nodes spelled A–H in the second table. For each
first-table swap pair, the generator samples a second table containing both
possible intermediate nodes and keeps that table fixed across the pair.
At inference, the first vocabulary argmax selects the query to the second
table. Invalid predictions count as errors. Each call writes one thought
before reading its query. This test supplies the table boundary, a fixed
digit-to-letter mapping and an external loop with two model calls. The
single-thought experiment instead learns from both tables in one prompt.

```sh
python -B -m experiments.attention.answer_curriculum --pythia ~/.cache/coconut-interchange/models/31m --slots --seed 4510 --modes first_bigram_hadamard first_bigram_additive
python -B -m experiments.attention.answer_curriculum --pythia ~/.cache/coconut-interchange/models/31m --slots --one-hop-only --save-one-hop ~/.cache/coconut-interchange/checkpoints/answer-slots-4513-hadamard.pt
```


## Observed results

Each count requires two correct answers per swap pair on a panel of 1,024 pairs.
Seed 4513 with first-layer Hadamard recovered 948 one-hop pairs and 869 pairs
with two model calls. Disabling binding during one-hop thought formation left
92 correct pairs. These three counts were reproduced by reloading the saved
checkpoint. Its SHA-256 is
`4d4101b0b29174a31c6cef22baca73a37db50d79edfa77260b0ba6fa90349aea`.

The original training run subsequently recovered one pair with both tables
in one thought after two-hop training. On the same seed and one-hop panel,
the slot objective gave 791 pairs for additive binding and 758 for stock
attention. On initialization 4510 Hadamard gave 894 one-hop pairs and 769
two-call pairs. Those counts come from the training logs observed during the
experiment. The [checkpoint evaluation](results/answer_checkpoint.json)
records the independently rerun measurements.

The [19-day research plan](19_day_plan.md) describes the next single-call test.
