# 12-way model x 256-way FSDP within a pod, 2-way DP across pods; split host 1:1 gradient transfers into small chunks and multiple flows to ease DCN congestion (`pod-level-dp-chunked-dcn-flows`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `network-bandwidth`
- Repositories: 1

Also known as: 12-way model x 256-way FSDP within a pod and 2-way DP across pods; split host 1:1 gradient transfers into small chunks and multiple flows to ease DCN congestion

## Cases

### [ref/google](../../analyses/ref__google.md)

- Evidence: [https://arxiv.org/abs/2204.02311 · Section 4 Training Infrastructure](https://arxiv.org/abs/2204.02311)
- Effect: claim: 1.3 GB per host pair per step, 81 Tbps aggregate burst, MFU 46.2% / HFU 57.8%; source: https://arxiv.org/abs/2204.02311; conditions: 6144 TPU v4, 1536 hosts, 2 pods
- Use in training: Spread gradient transfers when inter-node links are slow

