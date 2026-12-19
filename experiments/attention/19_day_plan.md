# A 19-day plan for two-hop binding inside Coconut

Can a model use the final fare label to learn two linked lookups inside one
Coconut forward call? The two-call experiment provides a reference with an
explicit intermediate token. The single-thought result motivates testing a
second continuous thought while keeping the intermediate private to the model.

| Days | Experiment | Deliverable |
|---|---|---|
| 1–3 | Reproduce the one-hop, two-call and single-thought scores. Freeze the training stream and evaluation generator. Reserve a fresh panel for final confirmation. | Per-seed baseline counts, environment, commands and checkpoint hashes |
| 4–8 | Compare one and two continuous thoughts on identical two-hop tables. Cross first-layer Hadamard, first-layer additive and stock attention with both thought counts. Use the same answer loss, slot layout, examples, optimizer steps and delayed query. | Paired success rates, wall time and peak memory |
| 9–12 | Swap the first links and the second fares separately. Disable binding during encoding and exchange thoughts between paired worlds. Test each trained model under both interventions. | Counts of predictions that follow the correct changed path |
| 13–16 | Confirm the leading setting on three initialization seeds and fresh tables. Test longer tables and shuffled table order. Randomize the assignment of names to training slots in a matched control. | Per-seed comparisons and paired bootstrap intervals over graph pairs |
| 17–19 | Reload the selected checkpoint, repeat generation, run the integration suite and record inference costs for the full model. | Reproduction commands, results, limitations and a decision on placement |

The primary comparison is the accuracy gain over the stronger matched
additive or stock control on the fresh four-entry panel. Report whether
the gain repeats across seeds and whether disabling the write removes it.
Use the two-call score to quantify the cost of making the intermediate
latent. Record single-thought failures and compute spent even if the new
placement yields no gain. This schedule describes proposed experiments.
