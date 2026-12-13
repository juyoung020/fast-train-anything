# ScatterMoE(Triton)·SonicMoE (`fused-moe-grouped-gemm-permute`)

- Category: `kernel-fusion`
- Bottleneck: `launch-overhead`, `load-imbalance`, `memory-roundtrip`
- Repositories: 3

Also known as: Gather sorted tokens into expert segments with Triton _padded_copy (autotuned BLOCK_X 64-256) for grouped GEMM / MoE expert loop as one grouped-GEMM kernel, with token reordering fused into the prologue and epilogue / Register ScatterMoE (Triton) and SonicMoE (CUTLASS cute-DSL) expert kernels into transformers experts_implementation

## Cases

### [axolotl-ai-cloud/axolotl](../../analyses/axolotl-ai-cloud__axolotl.md)

- Evidence: [src/axolotl/integrations/kernels/README.md · Kernels Integration](https://github.com/axolotl-ai-cloud/axolotl/blob/7ac782c813ce9c17f1e30ed8bf9a4864ebbf1ee7/src/axolotl/integrations/kernels/README.md)
- Use in training: Replace the expert loop with grouped GEMM in MoE fine-tuning
- Pitfalls: Routing stays in the model SparseMoEBlock; only expert forward is replaced
- Pitfalls: Hub kernel version 4 has invalid memory access in B200 backward -> branch pinned

### [databricks/megablocks](../../analyses/databricks__megablocks.md)

- Evidence: [megablocks/backend/kernels.py · _padded_copy](https://github.com/databricks/megablocks/blob/952db33d6eac334d22c61e47a0d5d41446298784/megablocks/backend/kernels.py)
- Use in training: permute/unpermute in one kernel.

### [unslothai/unsloth](../../analyses/unslothai__unsloth.md)

- Evidence: [unsloth/kernels/moe/grouped_gemm/kernels/forward.py · _grouped_gemm_forward_kernel (PERMUTE_X, PERMUTE_Y, USE_TMA_LOAD_W)](https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/moe/grouped_gemm/kernels/forward.py), [unsloth/kernels/moe/README.md · Optimizations](https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/moe/README.md)
- Use in training: Remove per-expert for loops and gather/scatter copies in MoE fine-tuning
- Pitfalls: TMA loads cannot permute, so PERMUTE_X is impossible when X is read via TMA
- Pitfalls: Separate configuration is needed for each of the 6 forward and backward grouped GEMMs so autotune is recommended

```
PERMUTE_X: tl.constexpr = False,  # gather X rows by routing
PERMUTE_Y: tl.constexpr = False,  # scatter Y rows by routing
FUSE_MUL_POST: tl.constexpr = False,  # multiply topk weight after gemm
USE_TMA_LOAD_W: tl.constexpr = False,  # TMA load for W
w_desc = tl.make_tensor_descriptor(..., block_shape = [1, BLOCK_SIZE_N, BLOCK_SIZE_K])
```

