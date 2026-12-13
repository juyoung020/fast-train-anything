# When the output matrix exceeds one warpgroup's registers, split it left/right and have two warpgroups alternately update 2 KV blocks (seesaw schedule) (`seesaw-split-output-schedule`)

- Category: `async-pipelining`
- Bottleneck: `register-pressure`, `tensor-core-underuse`
- Repositories: 1

Also known as: When the output matrix does not fit in one warpgroup's registers, split it left/right so two warpgroups alternately update two KV blocks (seesaw schedule)

## Cases

### [deepseek-ai/FlashMLA](../../analyses/deepseek-ai__FlashMLA.md)

- Evidence: [docs/20250422-new-kernel-deep-dive.md · High-Level Design of the New Kernel (seesaw scheduling)](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/docs/20250422-new-kernel-deep-dive.md)
- Effect: claim: 580 -> 660 TFlops (5-15% gain, compute-bound); source: README.md; conditions: H800 SXM5
- Use in training: When the accumulator is too large for ping-pong (two outputs), split one output across warpgroups and order the scale corrections to overlap CUDA cores and Tensor Cores
- Pitfalls: About 2% slower than the earlier ping-pong buffer version in memory-bound configs (doc)

```
5. [0] o_L <- o_L*scale_0 + p_0 V_0L
8. [1] o_R <- o_R*(scale_0*scale_1) + p_1 V_1R
9. [0] p_0 <- p_0*scale_1
10.[1] o_R <- o_R + p_0 V_0R
11.[0] o_L <- o_L*scale_1 + p_1 V_1L     # mathematically equivalent to online softmax
```

