# CPU thread issues RDMA PostSend so communication uses zero GPU SMs (`cpu-issued-rdma-zero-sm-comm`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `compute-bound`
- Repositories: 1

Also known as: CPU threads issue RDMA PostSend so communication uses 0 GPU SMs

## Cases

### [stepfun-ai/StepMesh](../../analyses/stepfun-ai__StepMesh.md)

- Evidence: [README.md · NetSend/NetRecv Threads, RDMATransport](https://github.com/stepfun-ai/StepMesh/blob/1a668434ee7494138ac67e48981fb700e6548305/README.md)
- Use in training: Keep communication kernels from taking GEMM SMs.
- Pitfalls: The CPU is in the path so it is not CPU-free

