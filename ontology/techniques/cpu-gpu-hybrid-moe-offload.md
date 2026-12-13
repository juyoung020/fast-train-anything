# MoE: hot experts and attention on GPU, rare experts in CPU memory computed on CPU; only activations cross PCIe, not weights (`cpu-gpu-hybrid-moe-offload`)

- Category: `multi-device`
- Bottleneck: `gpu-idle`, `memory-capacity`, `pcie-transfer`
- Repositories: 1

Also known as: In MoE, frequently used experts and attention on GPU, rare experts in CPU memory with CPU compute — only activations cross PCIe, not weights

## Cases

### [kvcache-ai/ktransformers](../../analyses/kvcache-ai__ktransformers.md)

- Evidence: [kt-kernel/operators/amx/moe_base.hpp · AMX_MOE_BASE](https://github.com/kvcache-ai/ktransformers/blob/48c983a37f7896a4f1956c0f6a2bc5963b32232f/kt-kernel/operators/amx/moe_base.hpp), [README.md · Heterogeneous expert placement (hot experts on GPU, cold experts on CPU)](https://github.com/kvcache-ai/ktransformers/blob/48c983a37f7896a4f1956c0f6a2bc5963b32232f/README.md)
- Effect: claim: 6-12x vs ZeRO-Offload on MoE SFT; source: README.md; conditions: Repo benchmark MoE SFT workload
- Use in training: For RL/SFT of MoE policies larger than VRAM, send only activations CPU<->GPU instead of weights and overlap CPU compute with GPU compute
- Pitfalls: If CPU expert compute takes longer than GPU compute the GPU idles — hot/cold placement must come from routing stats

