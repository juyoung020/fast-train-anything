# autocast(bf16) on bf16-capable GPUs: no GradScaler needed, GradScaler only for fp16; allow TF32 matmul/cuDNN (`bf16-autocast-no-scaler`)

- Category: `low-precision-training`
- Bottleneck: `communication`, `compute-bound`, `memory-bandwidth`, `tensor-core-underuse`
- Repositories: 4

Also known as: FSDP MixedPrecision with bf16 if available, otherwise fp16 / autocast(bf16) on bf16-capable GPUs — no GradScaler needed, GradScaler only for fp16. Allow TF32 matmul/cudnn / bf16 autocast (same exponent range as FP32, no grad scaler needed); fp16 rejected / bf16 compute and communication + fp32 master weights (mixed precision)

## Cases

### [karpathy/nanoGPT](../../analyses/karpathy__nanoGPT.md)

- Evidence: [train.py · dtype / ctx = torch.amp.autocast / allow_tf32 / GradScaler(enabled=(dtype == 'float16'))](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py)
- Use in training: Default precision setup.

### [kyegomez/OpenMythos](../../analyses/kyegomez__OpenMythos.md)

- Evidence: [training/3b_fine_web_edu.py · amp_dtype = torch.bfloat16 if bf16_ok else torch.float16; MixedPrecision](https://github.com/kyegomez/OpenMythos/blob/155430a88d2a98322fc4c79b2a067792c3c9579a/training/3b_fine_web_edu.py)
- Use in training: Halve memory and bandwidth with bf16 mixed precision when training large policies/world models.

### [llnl/professor](../../analyses/llnl__professor.md)

- Evidence: [src/professor/mltrainer.py · main (PROF_AMP, _amp_dtype)](https://github.com/llnl/professor/blob/975725b04c3bfe1233cfe448ef41852bc36ec8d0/src/professor/mltrainer.py)
- Use in training: Train policy/value nets with bf16 autocast and no loss-scaling code.
- Pitfalls: Forward-mode AD (Sobolev term) bypasses autocast, so that region runs in fp32 with autocast(enabled=False).

```
# bf16 only: fp16 would need a gradient scaler, bf16 has the exponent range of fp32
with torch.autocast("cuda", dtype=_amp_dtype, enabled=_amp_dtype is not None):
```

### [stanford-cs336/assignment2-systems](../../analyses/stanford-cs336__assignment2-systems.md)

- Evidence: [tests/adapters.py · get_fsdp compute_dtype](https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/tests/adapters.py), [https://huggingface.co/docs/transformers/main/en/perf_train_gpu_one · bf16 ... You can use bf16 without adding any loss scaling](https://huggingface.co/docs/transformers/main/en/perf_train_gpu_one), [https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html · Use mixed precision and AMP — up to 3x overall speedup](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)
- Effect: claim: AMP up to 3x (since Volta); source: https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html; conditions: Claim of the PyTorch tuning guide
- Use in training: Default precision for RL policy and value-network training is bf16 + fp32 master
- Pitfalls: fp16 needs loss scaling, bf16 does not (since Ampere)

