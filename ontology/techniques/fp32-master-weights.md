# FP32GradientAccumulator: FP32 weight copies and FP32 grads as views into one large flat buffer (`fp32-master-weights`)

- Category: `low-precision-training`
- Bottleneck: `communication`, `numerical-drift`
- Repositories: 2

Also known as: FP32GradientAccumulator — FP32 weight copies and FP32 grads live as views of one large flat buffer; accumulation steps add in FP32 without reduce / Forward uses BF16 params; updates run on an FP32 master copy (shard only) and are written back as BF16

## Cases

### [huggingface/nanotron](../../analyses/huggingface__nanotron.md)

- Evidence: [src/nanotron/optim/gradient_accumulator.py · FP32GradientAccumulator (build_grad_buffers, _contiguous_fp32_grad_buffer, big_flat_buffer)](https://github.com/huggingface/nanotron/blob/a1d47c7ef0f2442a25871e9d5aa4105313d1c37a/src/nanotron/optim/gradient_accumulator.py)
- Use in training: BF16 model + long gradient accumulation without precision loss; communicate only on the last accumulation step.
- Pitfalls: FP32 copies are created in the constructor, so it must be built after parameters are loaded (comment).

### [karpathy/llm.c](../../analyses/karpathy__llm.c.md)

- Evidence: [train_gpt2.cu · gpt2_allocate_state (master_weights, shard_num_parameters)](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.cu), [llmc/adamw.cuh · adamw_update (master_params_memory)](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/adamw.cuh)
- Use in training: Default recipe for BF16 training. Optimizer state and master in FP32, compute tensors in BF16.
- Pitfalls: Master is allocated only at ZeRO shard size to save memory.

