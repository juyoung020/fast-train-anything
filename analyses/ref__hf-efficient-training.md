# Reference document: Hugging Face — Methods and tools for efficient training on a single GPU

Source: https://huggingface.co/docs/transformers/main/en/perf_train_gpu_one (markdown: …/perf_train_gpu_one.md)

## Key points
- Batch size: powers of 2. For fp16 a multiple of 8, for A100 a multiple of 64 (tile and wave quantization).
- Gradient accumulation: 4×16 is better than 1×64 (more accumulation steps is slower). Gradient checkpointing greatly reduces memory but is about 20 % slower.
- Precision: fp16 has two copies of the weights (fp32 master), and bf16 needs no loss scaling. tf32 gives up to "16x" matrix-multiplication throughput on Ampere and later (the document's wording).
- Optimizers: adamw_apex_fused / adamw_torch_fused, 8-bit Adam, Adafactor (reduces state memory).
- Data: pinned memory + num_workers 4. Calling `empty_cache` often makes it about 10 % slower.
- torch.compile backend table, SDPA → FlashAttention-2 in fp16/bf16, Liger kernels (fused loss and RMSNorm).

## Linked techniques
- Related to bf16-autocast-no-scaler and selective-activation-recompute → stanford-cs336__assignment2-systems.yaml
