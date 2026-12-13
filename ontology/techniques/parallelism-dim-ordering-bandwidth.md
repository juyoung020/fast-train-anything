# 4D parallel order [TP, CP, PP, DP(FSDP)]: most bandwidth-hungry axis innermost (intra-server NVLink) (`parallelism-dim-ordering-bandwidth`)

- Category: `parallelism-model`
- Bottleneck: `communication`, `network-bandwidth`
- Repositories: 1

Also known as: 4D parallelism order [TP, CP, PP, DP(FSDP)] - the axis needing the most bandwidth innermost (NVLink within a server)

## Cases

### [ref/meta](../../analyses/ref__meta-llama3-llama4-pytorch-blogs.md)

- Evidence: [https://arxiv.org/abs/2407.21783 · 3.3.2 Parallelism for Model Scaling, Table 4](https://arxiv.org/abs/2407.21783)
- Effect: claim: BF16 MFU 38-43% on 16K H100; source: https://arxiv.org/abs/2407.21783; conditions: Table 4
- Use in training: Place parallel axes on inner links in order of communication volume.

