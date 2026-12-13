# nvidia-smi boost-slider --vboost 1 lowers memory clock and raises core clock (for compute-bound LLMs) (`gpu-clock-boost`)

- Category: `diagnose`
- Bottleneck: `compute-bound`
- Repositories: 1

Also known as: Lower the memory clock and raise the core clock with nvidia-smi boost-slider --vboost 1 (for compute-bound LLMs)

## Cases

### [NVIDIA-NeMo/Megatron-Bridge](../../analyses/NVIDIA-NeMo__Megatron-Bridge.md)

- Evidence: [docs/performance-guide.md · GPU Core Clock Optimization](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/2e5d458814049b7b4d9bbd20ec1ce5955d70dda8/docs/performance-guide.md)
- Use in training: Only after confirming compute-bound.
- Pitfalls: Counterproductive for memory-bandwidth-bound work (inferred).

