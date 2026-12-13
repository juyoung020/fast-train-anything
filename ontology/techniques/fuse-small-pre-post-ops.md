# Fuse Q-norm, Q-RoPE, attention, O-RoPE (conjugate) and FP8 cast into one kernel, removing small pre/post kernels (`fuse-small-pre-post-ops`)

- Category: `postprocessing-reduction`
- Bottleneck: `launch-overhead`, `memory-roundtrip`, `postprocessing-cost`, `preprocessing-cost`
- Repositories: 1

Also known as: Fuse Q-norm, Q-RoPE, attention, O-RoPE (conjugate) and FP8 cast into one kernel, removing small pre/post-processing kernels

## Cases

### [deepseek-ai/FlashMLA](../../analyses/deepseek-ai__FlashMLA.md)

- Evidence: [csrc/api/fused_norm_rope_attn_rope_cast_fwd.cpp · fused-norm-rope-attn-rope-cast](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/api/fused_norm_rope_attn_rope_cast_fwd.cpp), [README.md · Test & benchmark the fused norm RoPE attn RoPE cast kernel](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/README.md)
- Effect: claim: Fusing many small ops keeps TFlops equal or slightly higher; B200 prefill 1460 TFlops; source: README.md; conditions: B200, CUDA 13.3
- Use in training: Absorb normalization, positional encoding and dtype casts around the main op into the main kernel's prologue/epilogue
- Pitfalls: Fused kernels are less flexible (README's 'at the cost' wording)

