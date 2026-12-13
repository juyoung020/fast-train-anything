# Fine-grained H2D copies like KV blocks via GPUDirect RDMA NIC instead of the CUDA copy engine (`gdr-rdma-swap-in`)

- Category: `communication-overlap`
- Bottleneck: `gpu-idle`, `pcie-transfer`
- Repositories: 1

Also known as: Fragmented H2D copies like KV blocks go via GPUDirect RDMA NIC instead of the CUDA copy engine — saturates PCIe without using SMs; overlapped with forward per layer

## Cases

### [deepseek-ai/DeepInfer](../../analyses/deepseek-ai__DeepInfer.md)

- Evidence: [doc/inference_deployment_qa.md · How is the cache-related overhead overlapped away?](https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/doc/inference_deployment_qa.md)
- Use in training: Many small host→GPU transfers have poor copy-engine efficiency — batch them or use an RDMA path.

