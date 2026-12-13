# Set quantization scale granularity to MMA fragment ownership (warp, thread) so dequant happens directly in registers (`per-warp-quant-granularity`)

- Category: `quantization`
- Bottleneck: `instruction-throughput`, `numerical-drift`
- Repositories: 1

Also known as: Set quantization scales at the unit that owns the MMA fragment (warp, thread) so dequantization happens directly in registers

## Cases

### [thu-ml/SageAttention](../../analyses/thu-ml__SageAttention.md)

- Evidence: [sageattention/core.py · qk_quant_gran="per_warp" / per_thread_int8](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/core.py)
- Use in training: Match the block-scale size to the thread-data mapping so scale loads finish without a shared-memory round trip
- Pitfalls: Finer granularity raises scale storage and load cost

