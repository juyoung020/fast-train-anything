# Disaggregate attention and FFN (MoE) onto different GPU groups, hide RDMA round trips with a 3-stage micro-batch pipeline (`attention-ffn-disaggregation`)

- Category: `parallelism-model`
- Bottleneck: `communication`, `kv-cache-memory`, `tensor-core-underuse`
- Repositories: 1

Also known as: Split attention and FFN (MoE) onto different GPU groups and hide RDMA round trips with a 3-stage microbatch pipeline

## Cases

### [stepfun-ai/StepMesh](../../analyses/stepfun-ai__StepMesh.md)

- Evidence: [README.md · AFTensorWorker.PushPull / AFTensorServer.GetBatch·Respond](https://github.com/stepfun-ai/StepMesh/blob/1a668434ee7494138ac67e48981fb700e6548305/README.md), [https://arxiv.org/abs/2507.19427 · AFD 3-stage pipeline](https://arxiv.org/abs/2507.19427)
- Effect: claim: 4,039 tok/GPU/s (BF16 attention 3,321); source: https://arxiv.org/abs/2507.19427; conditions: 4K, FP8
- Use in training: In bulk RL-rollout decode, put attention (memory) and FFN (compute) on the hardware each suits.
- Pitfalls: The RDMA round trip must fit in the 272us per-layer budget - communication latency is directly throughput

```
50ms TPOT -> 16.6ms per stage, 61 layers -> about 272us budget per layer
Batch 6,144 = 3 microbatches x 2,048
```

