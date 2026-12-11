# LLM / transformer training
- Hotspots: attention, data loading/tokenization, optimizer step, communication, logging.
- Pillar `train`: fused attention kernels, mixed precision (bf16), activation checkpointing, fused optimizers, sharded optimizer state, overlapping communication; `prepost`: pre-tokenize, pinned memory, async checkpoints.
- bf16 changes results on purpose: judge with loss curves at equal wall-clock over several seeds, not per-function equivalence.
