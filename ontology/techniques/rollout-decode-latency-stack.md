# Attack single-sample decode latency: fp8 block-quantized rollout + DeepEP low-latency all2all + MTP speculative decoding (`rollout-decode-latency-stack`)

- Category: `speculative-decoding`
- Bottleneck: `communication`, `latency-bound`, `tail-latency`
- Repositories: 1

Also known as: Attack single-sample decoding latency - fp8 block-quantized rollout + DeepEP low-latency all2all + MTP speculative decoding

## Cases

### [THUDM/slime](../../analyses/THUDM__slime.md)

- Evidence: [docs/en/blogs/release_v0.1.0.md · Performance Optimization](https://github.com/THUDM/slime/blob/8ec3d9edd9d19ac08e989770dad502f9e3d4db89/docs/en/blogs/release_v0.1.0.md), [docs/en/advanced/speculative-decoding.md · speculative decoding](https://github.com/THUDM/slime/blob/8ec3d9edd9d19ac08e989770dad502f9e3d4db89/docs/en/advanced/speculative-decoding.md)
- Effect: claim: GLM4.5 355B-A32B single sample <10 -> 60-70 tokens/s; source: docs/en/blogs/release_v0.1.0.md; conditions: fp8+DeepEP+MTP
- Use in training: Directly raise the longest-response decoding speed, the upper bound of RL iteration time (monitor perf/longest_sample_tokens_per_sec)
- Pitfalls: Long calibration is impractical, so fp8 (without calibration) is chosen and train-inference mismatch is corrected with TIS
- Pitfalls: The draft model is not updated during training

