# StaticCapture includes autocast (fp16/bf16) + GradScaler inside the graph; AMP support decided from model meta (`low-precision-training`)

- Category: `low-precision-training`
- Bottleneck: `compute-bound`, `memory-bandwidth`
- Repositories: 1

Also known as: StaticCapture includes autocast (fp16/bf16) + GradScaler inside the graph and decides AMP support from model meta

## Cases

### [NVIDIA/physicsnemo](../../analyses/NVIDIA__physicsnemo.md)

- Evidence: [physicsnemo/utils/capture.py · _StaticCapture._amp_forward](https://github.com/NVIDIA/physicsnemo/blob/9e5d1e171a883940ba3cd512cabbf3abf559bac1/physicsnemo/utils/capture.py)
- Use in training: Train surrogate models in mixed precision
- Pitfalls: fp16 needs GradScaler, bf16 does not

