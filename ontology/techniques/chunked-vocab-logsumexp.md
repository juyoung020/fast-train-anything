# Two-stage softmax_with_temperature over large vocab: per-chunk (sum, max) then re-reduce (`chunked-vocab-logsumexp`)

- Category: `postprocessing-reduction`
- Bottleneck: `activation-memory`, `low-occupancy`, `memory-bandwidth`, `postprocessing-cost`, `register-pressure`
- Repositories: 2

Also known as: Large-vocabulary cross-entropy by logsumexp per vocabulary chunk then re-reduction / Two-stage softmax_with_temperature that reduces a large-vocabulary softmax by per-chunk (sum, max) and then re-reduces

## Cases

### [mlc-ai/mlc-llm](../../analyses/mlc-ai__mlc-llm.md)

- Evidence: [python/mlc_llm/compiler_pass/attach_softmax_with_temperature.py · AttachSoftmaxWithTemperature, _get_lse_and_softmax_func](https://github.com/mlc-ai/mlc-llm/blob/ca6274826acda36fc87c9f40218a8819318ff6bb/python/mlc_llm/compiler_pass/attach_softmax_with_temperature.py)
- Use in training: For sampling softmax with a small batch and large vocabulary, split the vocabulary axis so several blocks share the computation

```
"""Rewrites one-shot softmax into two-stage softmax."""
```

### [unslothai/unsloth](../../analyses/unslothai__unsloth.md)

- Evidence: [unsloth/kernels/cross_entropy_loss.py · _chunked_cross_entropy_forward](https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/cross_entropy_loss.py), [unsloth/kernels/cross_entropy_loss.py · _cross_entropy_backward](https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/cross_entropy_loss.py)
- Effect: claim: On B200, 8192 chunks with 4 warps are 1.5-1.9x over 65536 chunks with 32 warps; source: unsloth/kernels/cross_entropy_loss.py; conditions: bf16, vocab 128K-262K
- Use in training: Launch SFT/GRPO loss for 150k-260k-vocabulary models as a (row, chunk) 2D grid instead of one program per row
- Pitfalls: The gradient exp(x-lse)-1 of the label value rounds to 0 for confident labels -> computed as expm1(-loss) (Kahan trick)
- Pitfalls: The label range check is done on the device with torch._assert_async (no host synchronization)

```
256K vocab divided in 4 chunks
|-65536-| |-65536-| |-65536-| |-65536-|
Notice we can do logsumexp for each chunk and then
logsumexp[chunk_sum(logsumexp)] == logsumexp
y = tl.where(col_offsets == label_idx, _expm1_neg(loss), y)
```

