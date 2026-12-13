# axolotl-ai-cloud/axolotl — config-driven fine-tuning framework

## Overview
Bundles many acceleration techniques (multipack, LoRA fusion, CCE, Liger, expert kernels, CP/ALST, QAT/NVFP4) behind YAML flags. What is unique is the operation of MoE-kernel autotuning (neighborhood search, disk cache).

## Techniques
- **LoRA fusion**: unsloth-inspired, attention code strings are replaced with apply_qkv/apply_o, supports DDP, DeepSpeed and FSDP2.
- **Multipack**: boundaries are passed to FA with cu_seqlens; without FA a 4D mask (lower efficiency).
- **autotune-neighborhood-search**: for keys differing only in a size bucket (M_BUCKET etc.), only candidates around the nearest winner (distance 1–2) are measured. NVFP4 uses all 100+ candidates.
- **autotune-dispatch-cache-file**: winners are saved to a file and updated with the union across ranks at every checkpoint, solving the problem that differing per-rank benchmark times in EP became DeepEP combine barrier stragglers.
- **ScatterMoE/SonicMoE**: registered in the experts_implementation registry, with routing kept on the model side.
- **FP32 LoRA gradients**: BF16 GEMM inputs + FP32 output, only the adapter in FP32.

## Anti-patterns
Distributed training that uses only the in-process autotune cache.

## Sources
- https://github.com/axolotl-ai-cloud/axolotl/blob/7ac782c813ce9c17f1e30ed8bf9a4864ebbf1ee7/docs/lora_optims.qmd
- https://github.com/axolotl-ai-cloud/axolotl/blob/7ac782c813ce9c17f1e30ed8bf9a4864ebbf1ee7/docs/multipack.qmd
- https://github.com/axolotl-ai-cloud/axolotl/blob/7ac782c813ce9c17f1e30ed8bf9a4864ebbf1ee7/docs/optimizations.qmd
- https://github.com/axolotl-ai-cloud/axolotl/blob/7ac782c813ce9c17f1e30ed8bf9a4864ebbf1ee7/src/axolotl/integrations/kernels/README.md
- https://github.com/axolotl-ai-cloud/axolotl/blob/7ac782c813ce9c17f1e30ed8bf9a4864ebbf1ee7/src/axolotl/integrations/kernels/autotune_neighborhood.py
