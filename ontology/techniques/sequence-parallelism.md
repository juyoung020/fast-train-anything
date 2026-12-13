# Split TP all-reduce into reduce-scatter + all-gather, sharding LayerNorm/dropout activations along the sequence axis (`sequence-parallelism`)

- Category: `parallelism-model`
- Bottleneck: `activation-memory`
- Repositories: 1

Also known as: Split TP's all-reduce into reduce-scatter + all-gather so activations in LayerNorm/dropout regions are partitioned along the sequence axis

## Cases

### [NVIDIA/Megatron-LM](../../analyses/NVIDIA__Megatron-LM.md)

- Evidence: [megatron/core/tensor_parallel/layers.py · LinearWithGradAccumulationAndAsyncCommunication (sequence_parallel), gather_from_sequence_parallel_region / reduce_scatter_to_sequence_parallel_region](https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/tensor_parallel/layers.py)
- Use in training: If TP is already used, cuts activation memory by the TP factor with no added communication volume.

