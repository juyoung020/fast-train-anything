# Search the PCIe/NVLink/NIC topology graph to pick ring/tree paths and channel count (`topology-aware-channel-search`)

- Category: `multi-device`
- Bottleneck: `communication`, `network-bandwidth`
- Repositories: 1

Also known as: Traverse the PCIe, NVLink and NIC topology graph to decide ring and tree paths and channel counts

## Cases

### [NVIDIA/nccl](../../analyses/NVIDIA__nccl.md)

- Evidence: [src/graph/search.cc · graph search](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/search.cc), [src/graph/topo.cc · topology construction](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/topo.cc), [docs/contrib/architecture/learning/en/topology-and-tuning.md · topology and tuning](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/docs/contrib/architecture/learning/en/topology-and-tuning.md)
- Use in training: Before multi-GPU RL training, check the topology (nvidia-smi topo -m) and first compute the communication ceiling of a consumer board with only PCIe
- Pitfalls: The docs say to check hardware bandwidth first with nvidia-smi topo -m and nvbandwidth, then look at NCCL settings

