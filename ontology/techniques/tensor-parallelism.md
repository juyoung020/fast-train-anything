# Split Linear weights by column/row (Column/RowParallelLinear) so MLP and attention blocks need one all-reduce across GPUs (`tensor-parallelism`)

- Category: `parallelism-model`
- Bottleneck: `communication`, `memory-capacity`
- Repositories: 1

Also known as: Split Linear weights by column/row (Column/RowParallelLinear) so one all-reduce across GPUs partitions the MLP and attention blocks

## Cases

### [NVIDIA/Megatron-LM](../../analyses/NVIDIA__Megatron-LM.md)

- Evidence: [megatron/core/tensor_parallel/layers.py · ColumnParallelLinear / RowParallelLinear](https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/tensor_parallel/layers.py)
- Use in training: When the layer width does not fit on a single GPU. For small models, data parallelism comes first.
- Pitfalls: Only within the intra-node NVLink range (usually 8) - across nodes communication dominates.

