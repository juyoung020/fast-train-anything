# Assemble parallel results in model order and capture trace logs to replay in order, bitwise identical to serial (`deterministic-ordered-merge`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Assemble parallel results in model order, capture trace logs and replay them in order for bit-identical output to serial

## Cases

### [CNCKitchen/meshStep](../../analyses/CNCKitchen__meshStep.md)

- Evidence: [src/mesh/pool.ts · Module comment ("so it is the serial result exactly") / run (replays trace via capture array)](https://github.com/CNCKitchen/meshStep/blob/42d112de947e14dbcde1e1e86b66a6fbedb216ad/src/mesh/pool.ts)
- Use in training: Fix assembly order so results before and after parallelization can be compared bit-for-bit.

