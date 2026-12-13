# Remove one transformer layer from first and last PP stages to balance embedding/output memory and compute; micro-batch count N independent of stage count (`pp-stage-layer-balancing`)

- Category: `parallelism-model`
- Bottleneck: `load-imbalance`, `memory-capacity`
- Repositories: 1

Also known as: Remove one transformer layer each from the first and last PP stages to balance embedding and output-layer memory and compute, with the microbatch count N independent of the stage count

## Cases

### [ref/meta](../../analyses/ref__meta-llama3-llama4-pytorch-blogs.md)

- Evidence: [https://arxiv.org/abs/2407.21783 · 3.3.2 Pipeline parallelism improvements](https://arxiv.org/abs/2407.21783)
- Effect: claim: 8K-token pretraining without activation recomputation, together with freeing unneeded tensors immediately; source: https://arxiv.org/abs/2407.21783; conditions: 405B
- Use in training: Fix imbalance at the PP ends.

