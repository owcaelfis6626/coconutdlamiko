# Coconut

The code base is the official implementation of [Training Large Language Models to Reason in a Continuous Latent Space](https://arxiv.org/abs/2412.06769).

![coconut](assets/coconut.png)

## Single-vector memory experiments

This fork studies how a recurrent model can keep several key–value pairs
in one vector, update them, and answer a query revealed after the updates.

- **Weighted graph benchmark.** The 63,000 examples include balanced distractors
  and a delayed query. With explicit city keys and the same frozen Pythia
  weight encoder, Hadamard binding reached 93.1% versus 78.0% for the additive
  control at width 512. The 500 endpoint-swap pairs separated the variants
  more strongly. [Data](data/weighted_paths) · [Results and setup](#city-key-binding-with-a-frozen-pythia-encoder)
- **Decodable but Not Locally Writable.** The analysis separates the
  dimension needed to encode a state from the dimension needed to implement
  exact local affine updates. At width 128, an audited decoder completed
  371 of 384 paired histories after 128 writes. [Proof and reproduction](experiments/mutable_binding/README.md) · [Figure](experiments/mutable_binding/static-vs-mutable.pdf)
- **Language-to-memory interface.** On commands with two named registers,
  the long-horizon result depended mainly on choosing the intended address.
  The vector and exact-register controls reached the same score when given
  the same Pythia predictions. [Protocol](experiments/mutable_binding/README.md#selecting-an-address-among-two-names) · [Counts](experiments/mutable_binding/addressing_raw.json)

## Getting Started
Clone repo:
```
git clone git@github.com:facebookresearch/coconut.git
cd coconut
```

Setup environment:
```
conda create --name coconut python=3.12
conda activate coconut
pip install -r requirements.txt
```

The code relies on [wandb](https://wandb.ai/site/) for logging. Please log in your wandb account following this [document](https://docs.wandb.ai/ref/cli/wandb-login/) before running any experiments.

## Data

The data for training and evaluation should be presented as a json file like below:

```python
[
  {
    "question": "...",
    "answer": "...",
    "steps": ["...", "...", ...]
  },
  ...
]
```

The file should contain a list of data points. Each data point is composed of a question (str), an answer (str), and a list of steps (str), where each of them is a string.

For example, you can download and process the [GSM8K](https://arxiv.org/abs/2110.14168) dataset (with [augmented training and validation sets](https://github.com/da03/Internalize_CoT_Step_by_Step/tree/e06a32ee5e4cd117171daeb4755d2a97ece62761/data/gsm8k)) by running:

```bash
bash preprocessing/gsm_icot.bash
```

### Weighted paths with a delayed comparison

Each directory under `data/weighted_paths/{b1,b2,b4}` contains 20,000 training
graphs in `train.json` and 1,000 validation graphs in `val.json`. Regenerate
all six files with `python preprocessing/weighted_paths.py`.

Each `question` contains the starting point and shuffled directed edges. The
two `steps` list the reachable (city, cost) pairs after one and two hops.
The `answer` contains the complete comparison, for example
`Compare (Gdansk, 5) vs (Wroclaw, 5) -> (Gdansk, 5)`. The additional
`query` field identifies the supplied prefix through the arrow. The loader
inserts it after the thoughts and masks it in the training loss. At validation
time the model receives the comparison and generates the selected pair.

For a two-latent evaluation, use the Coconut settings in
`args/prosqa_coconut.yaml` with `max_latent_stage: 2`, `c_thought: 1` and the
train and validation paths for the chosen B. Evaluate at curriculum stage 2
or later. Earlier training stages include the remaining written steps before
the query. The standard Coconut decoder can still attend to the graph when it
answers, so accuracy alone cannot establish retention in a single vector.

The runner reports exact-match accuracy by `case_type`. The false option uses
an unreachable city (`node_ctrl`), a reachable endpoint with an unused cost
(`chg_ctrl`), another endpoint with the correct branch's total (`trap_fin`),
or another endpoint with the correct branch's first cost plus that endpoint's
second cost (`trap_mid`). B=1 contains the two controls. Each split balances
case frequencies and the correct option's position within each case.

Set `binding: hadamard` in a Coconut configuration to apply a gated
unbind/update/rebind operation to each continuous thought. A learned bipolar
key unbinds the previous state. An MLP predicts a value increment from that
read and the backbone proposal. The same key binds the increment back into
the previous state. A scalar gate initialized to zero scales the correction to the
original proposal. The `additive` control uses the same parameters with
subtraction and addition for reading and writing.

The [Pythia pilot](experiments/weighted_paths) tests a stricter readout. It
encodes the graph, computes two continuous states, and starts a fresh decoder
context containing the second state and the delayed query. It scores the LM
head's A/B logits for the left/right pair. Both variants update the last
transformer block and the binding module. Example invocation from the repo
root for 7,200 training graphs and all 3,000 validation graphs:

```bash
python -m experiments.weighted_paths.pilot pythia-14m --train-per-b 2400 --output pythia-14m-results.json
```

The same command accepts `pythia-31m`. The JSON reports store correct and total
counts by B and case type. The shuffled-state control rotates final vectors
between examples in each validation batch while preserving queries and labels.
With seed 42 and 7,200 training graphs, both 14M variants always selected the
right option (1,500/3,000 correct). At 31M the additive and Hadamard variants
scored 1,536 and 1,531 respectively. Shuffling states reduced each score by one
correct answer.

#### Pythia fine-tuning with supervision at each hop

The supervised run updates Pythia and a shared city-cost readout. It reads
the raw ASCII graph with the Pythia tokenizer and feeds the first continuous
state back into Pythia to compute the second. Both states are trained to
predict the cost or absence of every city at their corresponding hop. Only
the second state and two parsed candidates reach the final comparison. The
parser supplies labels and candidate IDs to the readout.

Run the matched additive and Hadamard variants on 24,000 training graphs and
all 3,000 validation graphs:

```bash
python -m experiments.weighted_paths.supervised --train-per-b 8000 --epochs 4 --output supervised.json
```

The report shows results by branch count and trap type after each epoch.
It also records exact frontier recovery, accuracy on reachable pairs, choices
from shuffled states, and accuracy on paired versions of each `trap_fin`
graph with the endpoint labels exchanged and the query held fixed.

#### Single-vector solver

Run the CPU solver from the repository root with NumPy installed. It takes
the same ASCII graph format as the dataset. With the query argument omitted,
it computes the two-hop state before reading one comparison from stdin.

```bash
python -m experiments.weighted_paths.solver solve experiments/weighted_paths/example.txt 'Compare (Wroclaw, 5) vs (Gdansk, 5) ->'
python -m experiments.weighted_paths.solver evaluate
```

The example prints `(Gdansk, 5)`. The solver exits with status 1 when the
vector gives no unique match. It accepts integer weights from 0 to 7, with
two-hop totals from 0 to 14. The default 1,024-coordinate state occupies
4 KiB in float32. During each hop it reads source costs from that vector and
writes the next frontier as a superposition. The answer is read from the
final vector with the candidate city keys. The graph parser is explicit, the
bipolar codes are fixed, and the 64 cost transitions are fitted from training
traces. This is a task-specific solver with a learned transition table.
The Pythia pilot above evaluates adaptation of a language model separately.

Regenerate the bundled transition table from the training split with
`python -m experiments.weighted_paths.solver fit experiments/weighted_paths/transition.json`.
Evaluation reports counts by branch count and trap type. The shuffled
control assigns each query the next example's final state. The counterfactual
control swaps the two endpoint labels on each `trap_fin` graph, holds the
query fixed, and requires both answers to be correct.

| Mode | B=1 | B=2 | B=4 | Shuffled state | Counterfactual pairs |
|---|---:|---:|---:|---:|---:|
| Hadamard | 1,000/1,000 | 1,000/1,000 | 1,000/1,000 | 1,446/3,000 | 500/500 |
| Additive | 1,000/1,000 | 708/1,000 | 696/1,000 | 1,544/3,000 | 0/500 |

#### City-key binding with a frozen Pythia encoder

The hybrid experiment encodes each edge sentence with Pythia-31M and fits a
small head to predict its weight from the frozen hidden state. An explicit
graph parser supplies only source and target IDs to the recurrent evaluator.
Each hop reads source costs from a single vector, applies the transition
table fitted from training traces, and writes the next frontier. The final
comparison receives only the vector and the candidate pairs. Additive and
Hadamard memory use the same predicted weights, transition table, codebooks
and dimensions. The two forms of binding are keyed by city. At each hop the
entire frontier advances.

```bash
python -m experiments.weighted_paths.keyed_pythia --output keyed.json
```

All weights for 156 ordered city pairs were withheld from edge-head
training. The head reached a mean of 92.4% on instances of those routes in
validation. The graph evaluator uses the full set of 3,000 validation graphs
with 500 endpoint-swap pairs. The same validation graphs and codebooks are used across runs. The three seeds
vary head training and the assignment used in the shuffled-state control.

| State width | Additive accuracy | Hadamard accuracy | Additive swap pairs | Hadamard swap pairs |
|---:|---:|---:|---:|---:|
| 128 | 76.9% | 91.8% | 13.4% | 85.2% |
| 256 | 78.2% | 92.0% | 6.5% | 85.9% |
| 512 | 78.0% | 93.1% | 1.1% | 87.5% |

The table shows means over the three head-training seeds. A write-only
control constructs exact final frontiers from validation labels and swaps
the two city–cost associations before encoding them. All 500 pairs collide
under addition of independent key and value codes at each width. None
collide under Hadamard binding. This experiment isolates the representation
under explicit routing and a fitted transition table. The separate
supervised Pythia experiment measures end-to-end adaptation from graph text.

## Arguments

The configuration of a run should be specified in a yaml file (an example can be found [here](args/gsm_coconut.yaml)).

- **General settings**

  - **project**: Project name for wandb
  - **save_path**: Your path to store the checkpoints
  - **only_eval**: If true, only load a model and test on the data from `val_path` (must used along with `load_model_path`). Otherwise, train the model on `train_path` and test on `val_path` after every epoch.

- **Method**
  - **coconut**: Train coconut model
  - **cot**: Train cot model
  - **no_thoughts**: Train coconut (w/o thought) model
  - **no_cot**: Train no-cot model

- **Training settings**

  - **c_thought**: Number of continuous thoughts for each reasoning step
  - **epochs_per_stage**: Number of epochs for every training stage
  - **max_latent_stage**: The maximum number of training stages (in addition to the initial stage)
  - **pad_latent_to_max**: If the number of reasoning steps is fewer than the index of current training stage, pad the number of continuous thoughts.
  - **save_only_improve**: Save the model only when there the best validation accuracy is updated. Recommended to set `False` for Coconut model training, because otherwise the checkpoints in the last stage might now get saved.
  - **uniform_prob**: The probability to mix data from other stages. 0 for standard experiment, 0.3 for analysis experiment.
  - **model_id**: Huggingface model id to load as the initialization, e.g., `openai-community/gpt2`
  - **load_model_path**: The path to a checkpoint to load. Used in two cases: (1) for evaluation (2) to initialize coconut from a CoT-tuned model.
  - **seed**: Random seed.
  - **resume**: The epoch to resume. Can be used when we want to skip the initial training stages.
  - **bf16**: Whether to use bf16 training.
  - **train_path**: Path to the training set.
  - **val_path**: Path to the validation or test set (depending on `only_eval`)
  - **reset_optimizer**: Whether to reset the optimizer when swtiching training stages.
  - **batch_size_training**: Batch size to train the model per GPU.
  - **debug**: If true, there is no wandb and model saving. A subset of data will be used.
  - **gradient_accumulation_steps**: Gradient accumulation steps
  - **num_epochs**: Maximum training epoches.
  - **lr**: Learning rate
  - **weight_decay**: Weight decay


## Training

Run the following commands (replacing `N_GPUS` and `PATH_TO_ARGS`):

```
torchrun --nnodes 1 --nproc_per_node N_GPUS run.py PATH_TO_ARGS
```

## Reproducing Experiments

Here we provide instructions to reproduce our experiments in the paper.

All the commands below assume 4 * A100 (80GB) GPUs. You may change the corresponding arguments in the config file (`batch_size_training`, `gradient_accumulation_steps`) and `nproc_per_node` when launching the run, to adapt your resources.


### GSM8K

Preprocessing data:

```bash
bash preprocessing/gsm_icot.bash
```

First train the model with CoT (as the stage 0 training)

```bash
torchrun --nnodes 1 --nproc_per_node 4 run.py args/gsm_cot.yaml
```

Select a checkpoint as the initialization of Coconut (the validation accuracy is expected to be around 40%). Replace the `load_model_path` in the [args/gsm_coconut.yaml](args/gsm_coconut.yaml) with your selected checkpoint, and run:

```bash
torchrun --nnodes 1 --nproc_per_node 4 run.py args/gsm_coconut.yaml
```

Find the checkpoint with best validation accuracy, and put the path as `load_model_path` in [args/gsm_coconut_eval.yaml](args/gsm_coconut_eval.yaml). To evaluate:

```bash
torchrun --nnodes 1 --nproc_per_node 4 run.py args/gsm_coconut_eval.yaml
```

### ProntoQA

Please clone the official [github repo](https://github.com/asaparov/prontoqa/tree/f0145b867b3c106285ec9ea1941a3f6eb7c6162d) of [ProntoQA](https://arxiv.org/pdf/2210.01240) and generate a raw dataset with:

```bash
cd prontoqa
python run_experiment.py --model-name json --model-size dummy --ordering random --num-trials 10000 --few-shot-examples 0 --ontology fictional --min-hops 5 --max-hops 5 --hops-skip 1
```

Then copy the generated `5hop_0shot_random.json` file to `data` directory, and preprocess the dataset with:

```bash
python preprocessing/prontoqa.py
```


Then run the following to train the model:
```bash
torchrun --nnodes 1 --nproc_per_node 4 run.py args/prontoqa_coconut.yaml
```

Find the checkpoint with best validation accuracy, and put the path as `load_model_path` in [args/prosqa_coconut_eval.yaml](args/prosqa_coconut_eval.yaml). To evaluate:

```bash
torchrun --nnodes 1 --nproc_per_node 4 run.py args/prosqa_coconut_eval.yaml
```


### ProsQA

The ProsQA dataset is at [data/prosqa_*.json](data).

Then run the following to train the model:
```bash
torchrun --nnodes 1 --nproc_per_node 4 run.py args/prosqa_coconut.yaml
```

Find the checkpoint with best validation accuracy, and put the path as `load_model_path` in [args/prosqa_coconut_eval.yaml](args/prosqa_coconut_eval.yaml). To evaluate:

```bash
torchrun --nnodes 1 --nproc_per_node 4 run.py args/prosqa_coconut_eval.yaml
```




## Citation
If you use this code base in your research, please cite our paper with the following BibTex entry:
```bibtex
@article{hao2024training,
  title={Training Large Language Models to Reason in a Continuous Latent Space},
  author={Hao, Shibo and Sukhbaatar, Sainbayar and Su, DiJia and Li, Xian and Hu, Zhiting and Weston, Jason and Tian, Yuandong},
  journal={arXiv preprint arXiv:2412.06769},
  year={2024}
}
```

## License
This code is released under the MIT license (see [LICENSE](LICENSE)).
## Hadamard binding inside attention

Use `binding: first_bigram_hadamard` in a Coconut configuration to multiply adjacent token representations before attention pooling in the first layer. The [implementation study](experiments/attention/README.md), [answer-label experiment](experiments/attention/answer_curriculum.md) and [19-day research plan](experiments/attention/19_day_plan.md) include training commands, measured results and the next two-hop comparisons.
