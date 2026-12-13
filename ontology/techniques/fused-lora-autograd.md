# Inject fused LoRA QKV/O/MLP autograd by patching attention code strings (multi-GPU support) (`fused-lora-autograd`)

- Category: `kernel-fusion`
- Bottleneck: `activation-memory`, `memory-roundtrip`, `python-overhead`
- Repositories: 2

Also known as: Fuse LoRA MLP/QKV block forward and backward into one hand-derived autograd.Function

## Cases

### [axolotl-ai-cloud/axolotl](../../analyses/axolotl-ai-cloud__axolotl.md)

- Evidence: [docs/lora_optims.qmd · ORIGINAL_QKV_CODE / PATCHED_QKV_CODE (apply_qkv, apply_o)](https://github.com/axolotl-ai-cloud/axolotl/blob/7ac782c813ce9c17f1e30ed8bf9a4864ebbf1ee7/docs/lora_optims.qmd)
- Use in training: Use unsloth-style fusion also in FSDP2/ZeRO multi-GPU training
- Pitfalls: Supported models are tied to exact matches of the original attention code strings
- Pitfalls: dropout and bias unsupported

```
query_states, key_states, value_states = self.apply_qkv(hidden_states)
attn_output = self.apply_o(attn_output)
```

### [unslothai/unsloth](../../analyses/unslothai__unsloth.md)

- Evidence: [unsloth/kernels/fast_lora.py · LoRA_MLP](https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/fast_lora.py), [unsloth/kernels/fast_lora.py · LoRA_QKV](https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/fast_lora.py), [unsloth/kernels/utils.py · matmul_lora](https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/utils.py)
- Use in training: In adapter training, Q/K/V share X@A (_shared_XA) and gradients accumulate in place with addmm_, creating no intermediate tensors
- Pitfalls: With dropout, lora_bias, DoRA, DTensor or forward-mode AD, the fused path is turned off and it returns to the default order (_needs_peft_forward, lora_first condition)
- Pitfalls: The gfx12 bf16 GEMM reads out of range unless the inner dimension is a multiple of 64 (_tokens_addmm_ tail padding)

```
### Down projection LoRA weights
dC/dAw =       h.T @ dY @ B.T
dC/dBw = A.T @ h.T @ dY
### Gate projection LoRA weights
dC/dAg =       X.T @ (D @ W.T * df * g) @ B.T
dC/dBg = A.T @ X.T @ (D @ W.T * df * g)
```

