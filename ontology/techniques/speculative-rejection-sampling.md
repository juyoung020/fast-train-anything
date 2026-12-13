# Verify draft tokens in one target-model pass, accept with u<p/q, resample from the residual distribution on rejection (`speculative-rejection-sampling`)

- Category: `speculative-decoding`
- Bottleneck: `latency-bound`, `memory-bandwidth`, `postprocessing-cost`
- Repositories: 2

Also known as: Match the draft sampler to the target temperature/seed for rejection sampling (p vs q comparison) / Verify draft tokens with one target-model pass and accept by probability ratio u<p/q, resampling from the residual distribution on rejection

## Cases

### [ggml-org/llama.cpp](../../analyses/ggml-org__llama.cpp.md)

- Evidence: [common/speculative.cpp · draft sampler rebuild (sparams.seed, samplers)](https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/common/speculative.cpp)
- Use in training: Draft and target distributions must use the same temperature for the acceptance probability formula to hold
- Pitfalls: Speculative decoding is disabled (warning) if draft and target vocab or BOS/EOS differ

```
// Rebuild seq_id's draft sampler at the target's temperature: rejection weighs q against p, so
// both have to sample alike. Only temp and seed carry over; the draft keeps its own top_k.
```

### [vllm-project/vllm](../../analyses/vllm-project__vllm.md)

- Evidence: [vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py · _rejection_kernel](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py)
- Use in training: If rollout-generation latency is the training bottleneck, draw several tokens ahead with a small draft model and verify them with the policy at once (distribution preserved)
- Pitfalls: Greedy mode must judge by argmax match and sampling mode by probability ratio for the output distribution to equal the target model's

```
u = tl_rand32(step_seed, pos, includes_zero=False)
...
accepted = u < rate
...
accepted = target_argmax == draft_sampled
```

