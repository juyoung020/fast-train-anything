# Layout that lets adaptive_r switch DP/EP/MP combos each iteration with no weight relocation cost (`adaptive-moe-parallelism-switch`)

- Category: `parallelism-model`
- Bottleneck: `communication`, `load-imbalance`
- Repositories: 1

Also known as: Lay out weights so that changing the DP/EP/MP combination every iteration via adaptive_r has no weight-relayout cost

## Cases

### [microsoft/Tutel](../../analyses/microsoft__Tutel.md)

- Evidence: [tutel/impls/moe_layer.py · adaptive_r](https://github.com/microsoft/Tutel/blob/f6610fd55b6b694ad9f033306b87cf37468f87c3/tutel/impls/moe_layer.py)
- Use in training: In MoE where routing load changes, pick the parallelism with the least communication per step.

