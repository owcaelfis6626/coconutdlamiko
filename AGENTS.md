# Hadamard binding inside the Transformer

This file guides work on finding a practical way to integrate Hadamard binding into Coconut's Transformer. Apply it only to that investigation and its prototypes.

## Starting point

- Read the binding sections of `README.md`, `experiments/attention/README.md`, and `experiments/attention/answer_curriculum.md`.
- Trace `run.py` and `coconut.py` through `binding.py` into `attention_binding.py`. Read `requirements.txt` and `tests/test_attention_binding.py` before editing. Check Git status and preserve existing work.
- Use Hadamard to mean elementwise multiplication for binding. Treat Walsh–Hadamard codebooks and transforms as distinct choices. The existing `hadamard` mode already binds inside attention before reduction over source tokens. Use it as the first integration baseline. The `step_hadamard` mode binds at completed thought steps and serves as a placement control.

## Investigation

1. Reproduce the smallest relevant existing test or experiment. Identify a concrete limitation of the current implementation and state what result would justify a change.
2. Specify the candidate operation, where it runs in the block, where its operands come from, and which axes it reduces. If the goal is to preserve independent source-specific bindings, apply the product before pooling and verify that the implementation preserves that property. Start with one reversible, opt-in prototype through the normal Coconut entry point.
3. Check outputs and gradients against a small explicit reference. Exercise causal masks, cached decoding and grouped-query attention where supported by the affected path. Verify that disabling binding recovers the stock path. Add a focused regression test for any bug fixed.
4. Compare with stock attention, the existing in-attention Hadamard mode, and a matched additive or post-pooling control if relevant to the hypothesis. Match data, seeds, training budget, supervision and readout. Measure held-out task accuracy and use paired fare swaps or frontier recovery when testing source-specific binding. Record any differences in evaluation inputs or priors.
5. Measure latency and peak memory on representative shapes before recommending a hot-path change. Prefer an equivalent factorization when it avoids materializing query-by-source-by-channel intermediates. Record the model, configuration, commands, seeds, software versions and device for results that inform the decision.

Start validation with `python -m unittest -v tests.test_attention_binding`. Expand to the affected experiment and generation paths as needed. Report the recommended placement and operation, the evidence supporting the recommendation, and any unverified behavior. Keep the work scoped to this investigation. Do not commit, push or publish unless asked.
