# Context parallelism via K/V all-gather instead of ring, sequence split into 2xCP chunks for causal mask load balance (small K/V under GQA) (`cp-allgather-kv`)

- Category: `parallelism-model`
- Bottleneck: `communication`, `load-imbalance`
- Repositories: 1

Also known as: Context parallelism uses K/V all-gather instead of a ring, splitting the sequence into 2xCP pieces to balance causal-mask load (K/V is small thanks to GQA)

## Cases

### [ref/meta](../../analyses/ref__meta-llama3-llama4-pytorch-blogs.md)

- Evidence: [https://arxiv.org/abs/2407.21783 · 3.3.2 Context parallelism](https://arxiv.org/abs/2407.21783)
- Use in training: 128K-context training.

