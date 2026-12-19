# Hadamard binding in Coconut

## Adjacent token binding

The original `hadamard` branch predicts both roles from the same value row.
In the first layer a fare token can have the same value under several
different names. Set `binding: first_bigram_hadamard` to give the first
layer direct access to adjacent pairs and leave the other attention layers
unchanged. Set `binding: bigram_hadamard` to apply it in every layer.
Both modes operate on every token, with no parser or field labels at inference.

Each head projects the normalized value row into two continuous vectors
\((a_j,p_j) = \sqrt{3d_h}\,\mathrm{normalize}(V_j) W\). For a causal query
at source position \(i\), the output before the head projection is

\[
Y_i=\sum_j A_{ij} V_j+
\tanh(g)\,a_i\odot\sum_j A_{ij}\bigl(p_j+a_{j-1}\odot p_j\bigr).
\]

The same address projection serves the write and the read. Only visible
neighbors contribute a pair. The first position has no predecessor, and
the current row must be visible to read. Cached calls use the corresponding
rows at the end of the value cache. The gate starts at zero. The
`first_bigram_additive` and `bigram_additive` controls replace
\(a_{j-1}\odot p_j\) with \(a_{j-1}+p_j\), retaining the multiplicative
read and matching the number of learned parameters at each placement.

With uniform attention and context-independent value rows, permuting the
fares preserves the sum of any function of one row and a fixed query.
The [kernel test](../../tests/test_attention_binding.py) constructs
two assignments with this property. Swapping the fares exchanges the two
coordinates of the Hadamard write while the additive sum stays fixed.
Learned attention weights and contextualized values can break this symmetry.

### Delayed fare recall

[The driver](recall.py) samples four distinct names from 26 and four
distinct fares from eight. For example, after seeing `A 3 M 0 C 7 X 5`
the model writes one thought. Coconut discards the prompt cache and
restarts positions. The LM sees only the thought, the end marker and
a name such as `C`. It must predict `7` with its ordinary vocabulary
argmax. Swapping the fares at two names changes the target and preserves
the question. A pair scores only when both answers are correct.

Training covers every query on 38,400 sampled tables (seed 741903). The auxiliary
target is the sum of independent Gaussian vectors indexed by the
(name, fare) pairs, drawn once with seed 243. All variants minimize
next-token cross-entropy plus five times the cosine distance between
the thought and that target. The test excludes training tables in any
order. It uses 2,048 disjoint pairs per load, shared across models and
initializations (test seeds 614215 and 614219). The eight-entry test
doubles the training load.

The one-layer GPT-NeoX model uses width 256, four heads, MLP width 512
and 40 tokens. Each run takes 1,200 AdamW steps with batches of 128,
learning rates 0.001 for the model and 0.005 for the added parameters,
and gradient clipping at 1. The table gives mean accuracy across
initialization seeds 4510, 4511 and 4512.

| Attention | Four entries, individual | Four entries, both | Eight entries, both |
|---|---:|---:|---:|
| Stock SDPA | 25.02% | 0.42% | 0.10% |
| `hadamard` | 24.87% | 0.80% | 0.15% |
| `bigram_additive` | 98.77% | 97.62% | 53.68% |
| `bigram_hadamard` | 99.65% | 99.30% | 87.66% |

With binding disabled only during thought formation, the trained
`bigram_hadamard` models recovered 0, 0 and 1 of 2,048 four-entry pairs.
With answer loss alone, seed 4510 recovered 148 of 2,048. These results
measure adjacent single-token associations. Multi-token names, graph
traversal and free-form answers require separate evaluation.

~~~bash
python -B -m experiments.attention.recall
python -B -m experiments.attention.recall --alignment 0 --seeds 4510 --modes bigram_hadamard bigram_additive
~~~

### Pretrained Pythia-31M

The six-layer test uses the local Pythia-31M snapshot specified in
the archived run records. Each space-prefixed letter and digit maps to
one token. All layers and the LM head train for 2,400 steps with batch
64 and rates 0.0002 for the model and 0.002 for added parameters.
Each arm also receives the same cosine loss with weight ten on the
start marker's first attention output before the dense projection.
The targets and evaluation tables match the one-layer experiment.
Only the added parameters depend on the initialization seed. The stock
model starts from fixed pretrained weights and uses zero dropout.

Each cell counts swaps with both answers correct out of 2,048.
We tried the first layer after observing poor all-layer results on
seed 4513. The second initialization uses the same held-out tables.

| Attention | Four entries, 4513 | Four entries, 4510 | Eight entries, 4513 | Eight entries, 4510 |
|---|---:|---:|---:|---:|
| Stock SDPA | 1,662 | 1,662 | 901 | 901 |
| `hadamard` | 22 | — | 10 | — |
| `bigram_additive` | 121 | — | 27 | — |
| `bigram_hadamard` | 108 | 1,100 | 38 | 507 |
| `first_bigram_additive` | 1,699 | 1,798 | 837 | 871 |
| `first_bigram_hadamard` | 1,899 | 1,785 | 1,044 | 1,003 |

Use the first-layer variant for this supervised recall task. The
Hadamard write beat stock attention at both loads on both seeds. It beat
the matched additive write on both seeds at eight entries. At four entries
the additive write won by 13 pairs on seed 4510. Disabling binding only
while forming the thought left 90 and 21 four-entry pairs correct for
`first_bigram_hadamard` and 1,697 and 1,129 for `first_bigram_additive`.
This intervention measures dependence on the write in the trained model.
It cannot establish that multiplication is necessary to solve the task.

With answer loss alone on seed 4513, `first_bigram_hadamard` recovered
32 of 2,048 four-entry pairs and one eight-entry pair. Stock attention
recovered 12 and zero. Turning off binding during thought formation left
31 four-entry pairs correct. The strong results above rely on the
auxiliary training targets in `recall.py`. The configuration flag alone
does not add those losses to `run.py`. The [answer-label experiments](answer_curriculum.md)
compare curricula and query-indexed state coordinates on one and two hops.

~~~bash
python -B -m experiments.attention.recall --pythia ~/.cache/coconut-interchange/models/31m --steps 2400 --batch 64 --seeds 4513
python -B -m experiments.attention.recall --pythia ~/.cache/coconut-interchange/models/31m --steps 2400 --batch 64 --seeds 4510 --modes bigram_hadamard
python -B -m experiments.attention.recall --pythia ~/.cache/coconut-interchange/models/31m --steps 2400 --batch 64 --seeds 4513 4510 --modes first_bigram_hadamard first_bigram_additive plain
python -B -m experiments.attention.recall --pythia ~/.cache/coconut-interchange/models/31m --steps 2400 --batch 64 --seeds 4513 --alignment 0 --modes first_bigram_hadamard plain
~~~

The separate [weighted-path runner](state_only.py) now trains with
two thought tokens and generates from the prompt through the query.
The previous runner used one thought and passed the gold answer and EOS
to generation. Coconut also fell back to value-derived addresses in its
keyed modes. The archived `results/state_only` scores predate these fixes.

### Inference cost

The recall runs used PyTorch 2.12.1+cu130 and Transformers 5.13.0 on an
RTX 5070 Ti, with BF16 autocast during training and FP32 evaluation.
The benchmark uses eight examples, eight heads, width 32, 128 source
positions and seed 4510. It times the attention operation with projections
already supplied. Times are CPU medians on one i5-8600K core in FP32.
Memory is additional peak tensor allocation on the GPU in BF16.
The host and GPU were shared during measurement. See the [run
records](results/recall.json) for model and tokenizer hashes, per-seed
scores and benchmark measurements.

| Attention | Causal prefill | One cached query | GPU prefill | GPU one query |
|---|---:|---:|---:|---:|
| Stock SDPA | 2.73 ms | 0.103 ms | 0.53 MiB | 0.005 MiB |
| `hadamard` | 27.00 ms | 10.50 ms | 12.02 MiB | 4.03 MiB |
| `bigram_hadamard` | 17.18 ms | 1.98 ms | 12.02 MiB | 3.03 MiB |

Both binding kernels materialize attention weights and recompute
projections over the cached values for each new query. The per-token
products avoid a query-by-source-by-channel intermediate.

The full Pythia-31M forward pass used eight tables with eight entries
each, or 17 prefix tokens and three fresh readout tokens per example. This
includes the six Transformer blocks on each pass and the vocabulary head
on the readout. With the gate parameter set to 0.4, the CPU medians were
36.98 ms for stock attention, 40.43 ms for `first_bigram_hadamard`,
43.78 ms for `bigram_hadamard` and 46.91 ms for `hadamard`. Additional
peak GPU allocation was 3.26 MiB for all four on these short inputs.
Longer sequences incur the attention costs above. GPU timing was affected
by other workloads.

~~~bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 taskset -c 5 python -B -O -m experiments.attention.recall --benchmark
OMP_NUM_THREADS=1 taskset -c 5 python -B -O -m experiments.attention.recall --benchmark
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 taskset -c 5 python -B -O -m experiments.attention.recall --benchmark --pythia ~/.cache/coconut-interchange/models/31m --modes plain first_bigram_hadamard bigram_hadamard hadamard
OMP_NUM_THREADS=1 taskset -c 5 python -B -O -m experiments.attention.recall --benchmark --pythia ~/.cache/coconut-interchange/models/31m --modes plain first_bigram_hadamard bigram_hadamard hadamard
~~~
