# jiaweizzhao/GaLore — gradient low-rank projection

## Overview
The paper's reference implementation (inactive since 2024-10). The optimizer wrapper (AdamW/AdamW8bit/Adafactor) projects the 2D gradient G to P^T G, runs Adam on an r×n state, and maps the update back with P.

## Speed and memory claims
LLaMA 7B pretraining on an RTX 4090 24GB (galore_adamw8bit_per_layer + checkpointing, batch 16): a memory-fit claim.

## Techniques
- **gradient-lowrank-projection**: `get_orthogonal_matrix` = fp32 SVD, projecting onto the smaller dimension (Vh[:r] if rows ≥ cols), updated every `update_proj_gap` (200) steps, scale multiplied after `project_back`.
- **Per-layer update hook**: step + zero_grad inside register_post_accumulate_grad_hook.

## Anti-patterns
The moments are used as is even when the subspace changes, causing a coordinate mismatch (pointed out by follow-up work). The SVD cost of large layers is a periodic spike.

## Sources
- https://github.com/jiaweizzhao/GaLore/blob/2cc66f88cce189e505affbb91042a8e77f5bf4e9/galore_torch/galore_projector.py
- https://github.com/jiaweizzhao/GaLore/blob/2cc66f88cce189e505affbb91042a8e77f5bf4e9/galore_torch/adamw.py
- https://github.com/jiaweizzhao/GaLore/blob/2cc66f88cce189e505affbb91042a8e77f5bf4e9/README.md
