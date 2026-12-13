# Keep Engram tables (addresses determined by input tokens only) in RDMA-registered host memory, background one-sided RDMA reads at forward start (`deterministic-address-host-offload`)

- Category: `memory-saving`
- Bottleneck: `memory-capacity`, `pcie-transfer`
- Repositories: 2

Also known as: Hash addresses are known before forward, so keep tables in host memory and prefetch asynchronously / Keep Engram tables, whose addresses are determined by input tokens alone, in host memory (RDMA-registered) and transfer in the background via one-way RDMA reads at forward start

## Cases

### [deepseek-ai/DeepInfer](../../analyses/deepseek-ai__DeepInfer.md)

- Evidence: [doc/inference_deployment_qa.md · How is Engram deployed?](https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/doc/inference_deployment_qa.md), [deepinfer/model_executor/models/v4_modules/engram.py · engram](https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/deepinfer/model_executor/models/v4_modules/engram.py)
- Effect: claim: Host offload overhead < 3% for a 100B-parameter table; source: https://arxiv.org/abs/2601.07372; conditions: paper
- Use in training: Keep large tables with predictable addresses (embeddings, lookups) on host and prefetch during earlier layers' compute.

### [deepseek-ai/Engram](../../analyses/deepseek-ai__Engram.md)

- Evidence: [README.md · System Efficiency](https://github.com/deepseek-ai/Engram/blob/fb7f84a21f91223715394a33a1dc24bbfb7f788e/README.md)
- Effect: claim: 100B table offload overhead < 3%; source: https://arxiv.org/abs/2601.07372; conditions: paper
- Use in training: Keep large embeddings outside HBM.

