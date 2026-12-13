# Train mostly in NVFP4 and switch to FP8/MXFP8 at the end (HEALING_ITER) to recover quality (`low-precision-then-heal`)

- Category: `low-precision-training`
- Bottleneck: `compute-bound`, `numerical-drift`, `tensor-core-underuse`
- Repositories: 1

## Cases

### [mlcommons/training_results_v6.0](../../analyses/mlcommons__training_results_v6.0.md)

- Evidence: [NVIDIA/benchmarks/llama2_70b_lora/implementations/nemo/callback_nvfp4.py · NVFP4Callback._healing_setup](https://github.com/mlcommons/training_results_v6.0/blob/eabf23a07b2a0c60a289ff871dc3a46fff0d0421/NVIDIA/benchmarks/llama2_70b_lora/implementations/nemo/callback_nvfp4.py), [NVIDIA/benchmarks/llama2_70b_lora/implementations/nemo/config_GB300_2x4x1xtp1pp1cp1_fp4.sh · HEALING_ITER=350, HEALING_PRECISION](https://github.com/mlcommons/training_results_v6.0/blob/eabf23a07b2a0c60a289ff871dc3a46fff0d0421/NVIDIA/benchmarks/llama2_70b_lora/implementations/nemo/config_GB300_2x4x1xtp1pp1cp1_fp4.sh)
- Use in training: A per-stage precision schedule - run the early and middle policy-training phases in low precision for speed and switch to higher precision only in the convergence phase
- Pitfalls: Setup with random Hadamard rotation (RHT) and 2D quantization turned off - must be re-checked per model and stage
- Pitfalls: Starting from a pre-quantized model (PRE_QUANTIZED_MODEL) cuts startup cost

```
export MAX_STEPS=550
export HEALING_ITER=350
export FP4_RECIPE="nvfp4"
export NVTE_NVFP4_DISABLE_RHT=1
export NVTE_NVFP4_DISABLE_2D_QUANTIZATION=1
export HEALING_PRECISION="FP8_DS" # Options: FP8_DS, MXFP8
```

