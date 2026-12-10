# Decodable but not locally writable

A short-paper candidate on the gap between **encoding a latent state** and
**implementing reliable state transitions in that encoding**. A fixed vector can
uniquely represent every assignment of values to keys while being too small for
exact, key-local affine updates. At the same dimension, a nonlinear decoder can
sometimes recover enough information to verify a local write and prevent drift.

The lower bound concerns exact real-affine implementations of a specified
family of updates. It does not bound generic nonlinear recurrent models, the
bit capacity of real vectors, or the memory required by a packed symbolic
register.

## A dimension separation

There are $B$ keys with values in $\mathbb F_p$, where $p$ is an odd prime.
A command chooses one key and applies $x_i\mapsto a x_i+b$ with $a\ne0$.
Let $E$ be any injective embedding of the full register into $\mathbb R^d$.
Assume each command has an exact real-affine implementation on the
embedded states, leaving the other register values unchanged.

**Proposition.** The state dimension must be at least $B(p-1)$. A direct sum
of centered one-hot codes attains the bound.

Every command permutes the finite set of embedded states, so its affine
map fixes their centroid. Centering and restricting to their linear span
gives a linear map. Composition and inverse identities hold on the
embedded states and therefore on their span. This defines a representation
of the product of the $B$ local affine permutation groups.

Restrict to the commuting translations of the $B$ keys. Their complexified
linear maps have order $p$ and are simultaneously diagonalizable. The joint
eigenspaces are labeled by characters $u\in\mathbb F_p^B$. Conjugating
by a command $x_i\mapsto a x_i$ scales the corresponding character coordinate
by a nonzero factor. Thus if one character with support $S$ occurs, all
$(p-1)^{|S|}$ characters with that support occur and contribute at least that
many dimensions. Every key lies in some occurring support. Otherwise its
translation would act trivially, contradicting injectivity. Since $p\ge3$,
each nonempty support contributes at least $|S|(p-1)$ dimensions. Summing
over the occurring supports proves the bound. Complexifying a real vector
space preserves its dimension over the respective scalar field.

By contrast, choose each entry in each independent key–value codeword
uniformly from $\{-1,1\}$. For two assignments differing at $r$ keys,
a single coordinate collides with probability
$\binom{2r}{r}2^{-2r}$. There are at most
$\binom Br [p(p-1)]^r/2$ distinct difference patterns up to sign. Equal
values at unchanged keys cancel. A union bound over these patterns gives

```text
Pr[any collision] <= sum_r binom(B,r) [p(p-1)]^r / 2
                           * (binom(2r,r) / 4^r)^d
```

With $B=16$, $p=17$, and $d=128$, this bound is below
$2^{-116}$, whereas exact affine updates require $d\ge256$.
This bound is for independent pair codewords. The Hadamard codebook shares
vectors across pairs, so the independence argument does not apply to it.

## Rollout and write audit

Two initial states have the same multiset of values, with two values exchanged.
They receive identical streams of key-local affine commands. The final query
names one of the exchanged keys and is revealed only after the stream. Each
update is bijective, so the query requires different answers in the two
histories. All other keys retain identical ground truth across the histories.
The paired score requires both queried outputs to be correct.

A local overwrite uses the most correlated old codeword, subtracts it, and
adds its updated replacement. A wrong read can make future reads worse. The
audited overwrite proposes a full assignment by coordinate descent or
approximate message passing, then requires its integer codeword to equal the
stored vector before writing. The proposal is scratch space and the only
persistent numerical memory is the vector. The strict audit rejects the
episode at its first failed reconstruction. At the tested amplitudes integer
additions and subtractions are exact in float32.

For an injective codebook and an exact initial sum, the audit is sound by
induction over accepted updates. Exact re-encoding identifies the unique
current assignment, and the recovered delta produces the next exact sum.
The statement is independent of rollout length. It gives no lower bound on
coverage, which depends on the proposal decoder and compute budget.
For the local-write baseline, the final read uses the same four-sweep
coordinate decoder as the four-sweep audited condition.

In the 384 paired episodes per setting used in the audit, with 16 keys and
128 coordinates, independent pair codes reached 100% paired recall before
any updates. After 128 local writes, the same late query scored 0.8%.
Four-sweep audited writes answered 82.0% of pairs and abstained on the rest,
with no accepted errors. This used 32.1 scored key reads per scheduled local
write on average, counting all histories including those that stopped.
Using that same four-sweep decoder and always committing its proposals
instead gave 98.7% paired accuracy at 16 keys, with five incorrect pairs
out of 384. The strict audit trades coverage for soundness. At 32 keys,
four-sweep coordinate descent certified no complete paired histories. The simple score-weighted write in the exploratory rollout was
insufficient to maintain long-horizon accuracy.

Using twelve AMP iterations raises coverage at 32 keys to 96.6% for
independent pair codes and 94.3% for Hadamard, with no accepted errors in
either run family. The local-write baselines scored 0.3% and 0.8%. For the
independent codes, the width is one quarter of the affine lower bound
($128$ versus $32(17-1)=512$), and the all-states collision bound is below
$2^{-115}$. AMP costs approximately 121 scored key reads per scheduled
local write at that load, excluding any claim about comparable hardware
latency. At 16 keys AMP verified all 384 pairs within four iterations per
write for both code families.

A separate least-squares fit recovers the optimal linear update in Frobenius
norm for a cyclic increment at one key. At 128 coordinates both codebook
families have relative target error around 0.5 and relative collateral change
around 0.49. At 256 coordinates and above, the fit is exact to numerical
precision. The fit supplies all codeword differences directly, so these
errors are independent of training or the dynamics of a learned encoder.

[Figure with linear fits and write-audit trajectories](static-vs-mutable.pdf)

## Related work and contribution boundary

Hadamard bind and sum are standard
[vector symbolic operations](https://pmc.ncbi.nlm.nih.gov/articles/PMC10588678/).
Liu et al. explicitly treat cleanup before overwrites in
[mutable vector-symbolic memory](https://openreview.net/pdf?id=MxZZKQfjg5).
Danihelka et al. combine recurrent learning and fixed-vector association in
[Associative Long Short-Term Memory](https://proceedings.mlr.press/v48/danihelka16.html).
Independent codewords with one choice per key are a
[sparse superposition code](https://arxiv.org/abs/1911.00771), a connection
which motivates the AMP proposal baseline. Shih et al. test whether a model's
downstream computation uses a changed internal register in
[Causal Registers in Scratchpad Reasoning](https://arxiv.org/abs/2606.29522).

The dimensional proof uses the character orbits of the register's
independent affine actions. It is related to
[linear dimension of group actions](https://arxiv.org/abs/2512.16079) and
[finite-state realization bounds for structured SSMs](https://arxiv.org/abs/2509.22284).
Chung et al. show that even affine trackers that implement exact transitions
have a separate obstruction to correcting state-relevant drift.
[Rethinking State Tracking through Error Control Dynamics](https://arxiv.org/abs/2605.07755)

The candidate contribution is the quantitative separation between static
injectivity and exact local affine dynamics, paired with a test that measures
how this distinction plays out under repeated edit operations. The audited
write demonstrates a way to trade computation and coverage for soundness
below the affine dimension bound. Packed symbolic state is a separate exact,
cheap baseline when addresses and values are supplied symbolically, so these
results by themselves do not establish an efficiency advantage over it. A
learned latent integration would need to show that a fast proposal preserves
coverage under the same query boundary and finite-precision state budget.

## Learned proposal schedule

The four-round decoder fits 16 scalar coefficients shared across codebooks.
They control softmax temperature, contribution from the previous estimate,
Onsager correction and damping. Training samples fresh bipolar and
Hadamard codebooks. Evaluation reuses the 32-key, 128-coordinate test
episodes and codebooks from the original AMP comparison. Every accepted
proposal still has to reproduce the stored integer codeword exactly.

The restart variant gives each attempt four learned rounds and up to twelve
ordinary AMP rounds. The continuation variant switches to ordinary AMP
after the learned rounds and allows at most twelve rounds in total.

```bash
OPENBLAS_NUM_THREADS=1 python -m experiments.mutable_binding.learned --output learned.json
OPENBLAS_NUM_THREADS=1 python -m experiments.mutable_binding.learned --warm learned.json --output learned_warm.json
```

After 128 writes, the continuation improved coverage at similar scored-key
work. Restarting AMP increased work without improving aggregate coverage.
The denominator is 384 paired episodes per code family. Scored key reads
are averaged per scheduled write per history and exclude the final query.

| Decoder | Independent pair codes | Key reads | Hadamard | Key reads |
|---|---:|---:|---:|---:|
| AMP, up to 12 rounds | 371/384 | 120.8 | 362/384 | 119.2 |
| Learned proposal with AMP restart | 371/384 | 136.2 | 362/384 | 134.0 |
| Learned proposal continuing into AMP | 383/384 | 121.7 | 376/384 | 120.8 |

## In-vector signatures

The signature layout uses the same 128 float32 coordinates for 32 keys.
Each key reserves one, two, or three coordinates for the low bits of its
value. All other coordinates are shared and hold the sum of independent
bipolar pair codes. Before each audit the decoder reads the signatures and
masks incompatible values in every AMP softmax. It still checks exact
equality on all 128 coordinates before committing the write. The signature
coordinates live inside the vector and there is no per-episode side table.

A pair of full assignments can collide only if each changed key switches
between values with the same signature. If the signature groups have sizes
$m_g$, replace $p(p-1)$ in the original collision bound by
$\sum_g m_g(m_g-1)$ and use only the shared width for the exponent. The
result bounds collision probability for independent bipolar pair codes.
With one signature bit per key the bound is below $2^{-84}$. With three
bits the bound is vacuous at this width.

The dense implementation still scores every value in the shared block.
Its projection count measures both forward and reverse dense products.
The count excludes the signature mask, exact equality check, and final
query. CPU times include these operations and depend on the machine,
batch size, NumPy BLAS, and concurrent load.

After 128 writes, one signature coordinate per key reduced the dense
projection count by 23.9% in the development sweep and 24.0% on new
episode seeds and codebooks. Both runs used at most 12 AMP rounds and the
same total width. Abstentions count against coverage and affected the
compute budgets of all reported runs.

| Layout | Development | Confirmation |
|---|---:|---:|
| Fully shared | 371/384 | 377/384 |
| One signature coordinate per key | 362/384 | 362/384 |
| Same one-coordinate layout with candidate masking disabled | — | 22/384 |

The signature layout used 11.1 s per confirmation seed at the median,
versus 16.9 s for dense AMP on this single-threaded CPU implementation.
The measured reduction trades off against lower coverage. All certified
paired histories in the reported sweeps gave correct outputs.

[Related work on partial outer codes for AMP](https://arxiv.org/abs/1705.02091)

```bash
OPENBLAS_NUM_THREADS=1 python -m experiments.mutable_binding.signatures --output signatures.json
OPENBLAS_NUM_THREADS=1 python -m experiments.mutable_binding.signatures --seeds 203 204 205 --bits 1 --blind --output signatures_confirm.json
```

### Exact correction of an AMP proposal

For unconverged states, enumerate each permitted one-key change to the
current proposal. Look up a single delta equal to the residual, or two
deltas from distinct keys whose sum equals it. A weighted integer
projection of the first 16 coordinates indexes candidates. It only filters
the search. A proposed correction passes when the complete re-encoded
vector equals the stored vector. This uses scratch space during the audit
and leaves the persistent state width unchanged.

```bash
OPENBLAS_NUM_THREADS=1 python -m experiments.mutable_binding.signatures --seeds 200 201 202 203 204 205 --bits 1 2 --repair --skip-baseline --output signatures_repair.json
OPENBLAS_NUM_THREADS=1 python -m experiments.mutable_binding.signatures --seeds 200 201 202 203 204 205 --bits 1 --repair-rounds 3 --skip-baseline --output signatures_repair_early.json
```

Across six seeds and 768 pairs, final-round repair raised coverage from
724 to 726 paired histories. In the first three seeds, two signature
coordinates plus final-round repair raised coverage from 299 to 305 pairs
of 384. Early repair after round three preserved the one-coordinate result
of 724 pairs. It reduced dense projection MACs by another 9.0% relative
to the one-coordinate decoder, but its Python search increased median time
from 11.1 s to 12.5 s per seed. The repair attempts and recoveries in the
JSON include audits at the readout horizons. The projection count only
covers writes.

In an independent diagnostic of 24,576 exact states with one signature
coordinate per key, 8,409 of the 16,545 unresolved round-three proposals
were within two key edits of the exact state. At round twelve, only one of
ten unresolved proposals was within two edits. This accounts for the
different uses of early and late repair. The final-round experiment
hashed entire integer deltas. The early experiment used the first 16
coordinates to index the same exact search.

### Batched and indexed one-key repair

The batched repair compares residual fingerprints against all allowed
one-key edits using NumPy arrays. The indexed version computes the fixed
table of all possible one-key fingerprint changes at initialization.
Each lookup checks that the proposed old and new values agree with the
current assignment and signature. Both versions use the full residual
for the final equality check. The index depends only on the fixed
codebook and is outside the per-episode state, as is the codebook itself.
For 32 keys with 17 values the index stores 8,704 ordered edits in four
64-bit arrays, or 272 KiB. Index construction is included in the timing.
The persistent state uses 512 bytes per history.

The benchmark rotates policy order across seeds. All three policies
receive the same states, codebooks, and command streams within a seed.
The candidate check is applied after AMP round three, with the original
twelve-round limit for states it does not resolve.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.mutable_binding.signatures --seeds 200 201 202 203 204 205 --bits 1 --repair-rounds 3 --compare-batched --output signatures_batched.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.mutable_binding.signatures --seeds 206 207 208 --bits 1 --repair-rounds 3 --compare-indexed --output signatures_indexed.json
```

Across six seeds on a single-threaded Intel Core i5-8600K with NumPy 2.5.4,
the batched one-key variant was 8.4% faster than the unmodified signature
decoder by the median of paired timing ratios. Both covered 724/768 paired
histories. Two-key repair reduced projection work further, but was 4.9%
slower than the decoder without repair.

On three fresh codebooks, the indexed variant was 9.8% faster than the
decoder without repair and covered the same 346/384 pairs. Its reported counts at every
horizon matched the batched one-key version in each seed. The indexed version took 10.1 s per seed at the median, compared
with 10.4 s for batch search and 11.1 s without repair. The timing includes
state simulation and all tested query horizons.

### Reverse projections for unresolved states

After certification, an accepted row never uses its next residual.
Pruning computes softmax and projects back only for unresolved rows
that have another iteration available. The comparison uses the indexed
one-key repair in both arms. Projection accounting includes the
intermediate query horizons as well as writes.

On six fresh codebooks, the two arms agreed on every reported validation
count and recovered proposal count. Both completed 729/768 paired histories.
Pruning reduced reverse projection rows by 27.1% and the combined forward
and reverse projection MACs by 13.5%. The median paired reduction in elapsed
time was 13.1%, with per-arm medians of 10.37 s and 9.05 s.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.mutable_binding.signatures --seeds 209 210 211 212 213 214 --bits 1 --repair-rounds 3 --compare-reverse --output signatures_reverse.json
```

## Audit under sparse coordinate corruption

For independent bipolar pair codes, the probability of agreement at one
coordinate for two assignments differing at $r$ keys is
$q_r=\binom{2r}{r}/4^r$. Their Hamming distance has distribution
$\mathrm{Binomial}(d,1-q_r)$. Replacing $q_r^d$ in the collision bound
with the lower tail through distance $2t$ bounds the probability that
two codewords can both lie within distance $t$ of a corrupted vector.
For 32 keys, 17 values and width 128, this probability is below
$2^{-102}$ for one corrupted coordinate and below $2^{-75}$ for four.
The bound is over random independent codebooks and permits adversarial
coordinate positions and magnitudes within the radius.

The decoder proposes assignments from the noisy vector. An assignment
passes only when its codeword differs from the observed vector in at
most $t$ coordinates. If the true vector is within that radius and the
codebook has minimum Hamming distance above $2t$, a passing assignment
is necessarily correct. The exact codeword can then be restored before
applying the command. The bound controls incorrect acceptance and gives
no guarantee that AMP will produce a passing candidate.

The rollout adds signed integer errors at distinct, uniformly sampled
coordinates before every write. Both fault magnitudes are even so the
corruptions preserve the parity of the original shared sums. The
evaluation uses fully shared independent pair codes, where the certificate
needs no assumption about the reliability of private signatures.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.mutable_binding.noisy --output noisy.json
```

After 128 edits, the noiseless decoder covered 188/192 pairs. One
magnitude-two error per write covered 187/192. Four magnitude-two errors
also covered 187/192. Four magnitude-eight errors reduced coverage to
133/192. Every accepted write was checked against the oracle during the
experiment, with zero wrong acceptances.

A restart for failed proposals improved the four-error magnitude-eight
condition to 163/192 pairs. During the restart it excludes the largest
four residual coordinates from scoring beginning at round five, and
retains the original all-coordinate Hamming certificate. It attempted
84 restarts and recovered 49 writes across the three paired workloads.
The trimmed schedule was chosen in an exploratory run and the rollout
comparison uses the same three seeds as the untrimmed baseline.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.mutable_binding.noisy --fallback-trim-after 5 --output noisy_trim.json
```

### A sparse error channel for fallback proposals

A GAMP fallback approximates the posterior of each coordinate's error under
a mixture of a zero atom and signed errors of magnitudes 4, 8, and 12.
Its input denoiser retains the one-value-per-key constraint. The mixture
is independent across coordinates and approximates the experimental sampler,
which chooses exactly four coordinates without replacement. The assumed
magnitudes and damping are fixed across evaluation codebooks. Only the
original Hamming check certifies a candidate.

The comparison uses new codebooks and noise streams, with magnitudes 8 and
10. The latter is absent from the model's discrete support. The two
fallbacks start only after 12 failed AMP rounds and have up to 12 rounds
of their own. Plain AMP at 24 rounds provides a matched iteration-limit
control. Added work is measured in scored key reads; each channel decoder
sweep also computes coordinate-level posterior probabilities, so equal
read counts do not imply equal FLOPs.

[Generalized approximate message passing](https://arxiv.org/abs/1010.5141)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.mutable_binding.noisy --seed 215 216 217 --compare-channels --output noisy_channel.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.mutable_binding.noisy --seed 215 216 217 --extended --output noisy_extended.json
```

| Proposal policy | Four magnitude-8 errors | Four magnitude-10 errors |
|---|---:|---:|
| AMP, 12 rounds | 132/192 | 36/192 |
| AMP, 24 rounds | 169/192 | 94/192 |
| AMP with trimmed retry | 158/192 | 94/192 |
| AMP with the sparse-channel GAMP retry | 157/192 | 105/192 |

The better fallback depends on corruption magnitude. Additional ordinary
AMP iterations give the best coverage at magnitude eight. At magnitude
ten, the sparse-channel retry exceeds the matched 24-round baseline by
11 pairs. These are counts from three codebooks, with zero incorrect
accepted writes in the oracle check. The decoder still abstains if neither
proposal can pass the certificate.

## Text commands with Pythia

The hybrid executor uses Pythia-31M to read one English command at a
time. The reader predicts a register, a multiplier, and an offset.
The executor applies the decoded affine permutation modulo 17 after
auditing the vector. The paired test reveals the query key after the
command stream. Numeric initial values and the query key are supplied
directly. The language model reads only the command sentences.

The split holds out 20% of complete (key, multiplier, offset) triples
across all templates. The second test also holds out both command
templates, placing the offset before the multiplier. Models trained
for five epochs on 27,852 prompts. The order-balanced reader uses the
same total number of prompts and includes both orders in training.
The pointer reader additionally extracts the two unsigned numeral
spans using the tokenizer offsets. A shared role head scores which span
is the multiplier, then copies the two literal values. The model still
identifies the register and decides the roles. Zero is disallowed as
a multiplier under the task definition.

Three rollout conditions separate errors. The oracle command stream
tests recovery under correct actions. Exact integer registers with
learned commands measure language errors in isolation. Audited vector
memory with learned commands combines both. The certificate checks the
state implied by the actually decoded commands. Rollout accuracy is
judged against the intended commands. The oracle and language runs
use the same underlying action triples and query keys.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -m experiments.mutable_binding.language --output language.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -m experiments.mutable_binding.language --order-balanced --output language_balanced.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -m experiments.mutable_binding.language --order-balanced --pointer --output language_pointer.json
```

| Reader | Correct commands in new forms | Exact registers with learned commands | Audited vector with learned commands |
|---|---:|---:|---:|
| Direct, one order in training | 194/3,482 | 6/192 | 5/192 |
| Direct, balanced order | 511/3,482 | 7/192 | 7/192 |
| Pointer, balanced order | 1,974/3,482 | 38/192 | 37/192 |

All three readers parse all 6,964 held-out triples rendered in the seen
forms correctly and solve 190/192 paired queries after 128 writes,
matching the vector oracle. In novel forms the pointer reduces language
errors substantially, yet the remaining role errors compound. Relative
to exact registers with the same learned commands, the vector contributes
at most one additional incorrect or unanswered pair in each comparison.
The study uses one training seed per reader and three paired rollout
seeds. The two novel forms change both numeral order and wording, so
the results do not isolate order from lexical generalization.

### Argument order versus vocabulary

The controlled test crosses the order of the addends with two vocabulary
pairs in the same expression frame. The first pair, `sum/product`, is
withheld as a combination from varied training examples even when its
individual words are seen. The second pair, `addition/multiplication`,
is withheld as words in the supervised expressions. The test additionally
reverses the two factors inside multiplication while holding the outer
offset-first order fixed.

Every form evaluates the same 1,741 held-out actions. A stricter readout
requires both commands in each of 160 pairs to be correct. In each pair,
the two different nonzero numerals are exchanged and all other words stay
fixed. Both intended actions are held out from training. The training
variants retain four prompts for each of the 6,963 training actions.
Expression diversification varies the outer addition; clause
diversification also varies the sentence frame; operand diversification
also reverses the order of factors and varies the wording of multiplication.
The variants use different nonpadding token counts, which the reports
record. A seven-epoch direct pointer control checks whether additional
tokens in the original training forms explain the outcome.

The original novel forms guided this investigation and are development
tests. The additional six-form challenge is an independent test of
unseen sentence templates after the operand-order design was chosen.
The pointer still requires two explicit nonnegative numerals and names
from the fixed register vocabulary.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -m experiments.mutable_binding.language --order-balanced --pointer --factorial --syntax-diverse --clause-diverse --operand-diverse --output language_operand_diverse.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -m experiments.mutable_binding.language --order-balanced --pointer --syntax-diverse --clause-diverse --operand-diverse --challenge --training-seed 20261213 --output language_challenge.json
```

| Training examples | Original novel forms | Reversed factors, `sum/product` | Both swapped commands in that cell |
|---|---:|---:|---:|
| Original pointer, five epochs | 1,974/3,482 | 233/1,741 | 0/160 |
| Original pointer, seven epochs | 1,974/3,482 | 233/1,741 | 0/160 |
| Diverse expressions | 1,974/3,482 | 233/1,741 | 0/160 |
| Diverse sentence frames | 1,974/3,482 | 233/1,741 | 0/160 |
| Matched vocabulary and frames with fixed factor order | 1,974/3,482 | 233/1,741 | 0/160 |
| Both factor orders | 3,482/3,482 | 1,741/1,741 | 160/160 |

The matched vocabulary control consumes the same random choices for frames
and vocabulary as the operand-diverse training. It fixes only the factor
order. In the 233 baseline successes under reversal, there are exactly
233 examples with either equal numerals or a zero offset. These cases are
determined even by an otherwise reversed numeral assignment. The diverse
reader is perfect across all six controlled forms and all 960 swapped
pairs in each of two training runs. Both runs reach 190/192 in the audited
128-write rollout for the original novel forms, matching the action oracle.
The seven-epoch pointer control receives 2.680 million nonpadding tokens,
compared with 2.324 million for the five-epoch operand-diverse reader.

| Reader on independent challenge forms | Parsed commands | Exact registers with parsed commands | Audited vector with parsed commands |
|---|---:|---:|---:|
| Original pointer | 9,668/10,446 | 145/192 | 144/192 |
| Both factor orders | 9,876/10,446 | 152/192 | 149/192 |

The largest remaining error is in the two-sentence command that names
the register in the first sentence and says to store the result back in
the second. The diverse reader handles 1,229 of 1,741 cases in this form,
versus 982 for the original pointer. The independent challenge uses one
matched training seed and three rollout seeds.

### Sentence boundaries and field controls

A boundary intervention pairs each held-out action with a joined and a
split rendering of the same words. The texts differ only in a semicolon
versus a period and in capitalization of the following word. The test
includes three construction families with neither training template
present. Both renderings have the same intended register and numeric
roles. Their predictions can agree without being correct.

The base reader uses the earlier operand-diverse data. Joined and split
training each replace two prompts for every other training action, leaving
all action labels and the total of 27,852 prompts unchanged. They use the
same replacements apart from punctuation and capitalization. Mixed
training alternates between the joined and split renderings for the
replaced actions. All arms test on the paired boundaries and the earlier
six-form challenge. The paired boundary suite is new. The challenge suite
guided the experiment.

Exact integer execution is repeated with the model's register replaced
by the intended register, and separately with its numeric roles replaced
by the intended roles. These are diagnostic interventions. The audited
vector rollouts receive the model's original output fields.

```bash
for setting in base joined split mixed; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -m experiments.mutable_binding.discourse --training "$setting" --output "discourse_${setting}.json"
done
```

The following command scores pool three training seeds. The rollout
columns refer to seed 20261213 and 192 paired histories per condition.

| Training | Both punctuations correct | Six challenge forms | Challenge range by seed | Boundary rollout | Challenge rollout |
|---|---:|---:|---:|---:|---:|
| base | 15,161/15,669 | 28,113/31,338 | 8,945–9,876 / 10,446 | 152/192 | 149/192 |
| joined | 14,598/15,669 | 26,005/31,338 | 6,117–10,439 / 10,446 | 124/192 | 189/192 |
| split | 14,026/15,669 | 28,038/31,338 | 8,650–10,414 / 10,446 | 176/192 | 111/192 |
| mixed | 15,615/15,669 | 24,964/31,338 | 7,097–9,162 / 10,446 | 190/192 | 118/192 |

Changing the test boundary leaves the prediction unchanged in 62,472 of
62,676 pairs across these experiments. Mixed training has the highest
paired-boundary coverage, while no one punctuation schedule consistently
outperforms the base reader on the wider challenge set. At seed 20261213,
giving the base model the intended register raises the integer boundary
rollout from 153 to 192 correct pairs. Giving it the numeric roles does
not change that result. For the six-form challenge, those interventions
raise the base reader from 152 to 165 and 177 pairs, respectively. Boundary
agreement therefore captures a weaker property than semantic correctness.

### Selecting an address among two names

Each command names a writable register and a second register that stays
unchanged. A shared pointer scores both name spans. The raw arm sees the
name text. The masked arm sees the same generic word at both spans and
uses a lexical table to map the chosen position back to its register.
Training and evaluation use disjoint unordered key pairs. Both actions
in an evaluation pair are held out, and swapping the names in the
sentence must reverse the target without changing the numeric operation.
The first- and last-mention heuristics each find the intended register
on 1,930 of 3,860 pairs. With masked names, the two commands in a pair
are identical at the input to the neural network. The selected position
is mapped to the corresponding name separately in each text.

| Reader | Known names, both commands correct | New aliases, both commands correct | New aliases, end-to-end after 128 writes |
|---|---:|---:|---:|
| Raw name spans | 2,124/3,860 | 2,176/3,860 | 24/192 |
| Masked name spans | 965/3,860 | 965/3,860 | 3/192 |
| Correct actions supplied directly | — | — | 191/192 |

The models use one matched training seed, 27,852 training prompts per
epoch, and three rollout seeds. The exact integer baseline with the
same learned actions gives the same late-query counts as the audited
vector in both cases. The new aliases refer to the same register indices
through an explicit lookup. This test measures contextual selection
among supplied candidates under a restricted English command grammar.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -m experiments.mutable_binding.addressing --output addressing_raw.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -m experiments.mutable_binding.addressing --masked --output addressing_masked.json
```

## Reproduction

Run from the repository root with NumPy. JSON reports include all individual
codebook seeds and horizons. The AMP comparison uses the same evaluation
streams as the coordinate-descent audit.

```bash
OPENBLAS_NUM_THREADS=1 python -m experiments.mutable_binding.benchmark --output rollout.json
OPENBLAS_NUM_THREADS=1 python -m experiments.mutable_binding.certified --output certification.json
OPENBLAS_NUM_THREADS=1 python -m experiments.mutable_binding.certified --amp --output certification_amp.json
OPENBLAS_NUM_THREADS=1 python -m experiments.mutable_binding.certified --commit-uncertified --output certification_unchecked.json
OPENBLAS_NUM_THREADS=1 python -m experiments.mutable_binding.linear_action --output linear_action.json
```
