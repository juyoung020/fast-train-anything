# Hierarchical all-reduce: intra-node reduce (NVLink/shared memory), inter-node all-reduce, intra-node broadcast (`hierarchical-allreduce`)

- Category: `multi-device`
- Bottleneck: `communication`, `network-bandwidth`
- Repositories: 1

Also known as: Hierarchical all-reduce; intra-node reduce (NVLink/shared memory) → inter-node all-reduce → intra-node broadcast

## Cases

### [horovod/horovod](../../analyses/horovod__horovod.md)

- Evidence: [horovod/common/parameter_manager.cc · hierarchical_allreduce tuning item](https://github.com/horovod/horovod/blob/369fe98d228e40c374e21a65fb2028e2a78bd0dc/horovod/common/parameter_manager.cc)
- Use in training: Cut inter-node bytes when intra-node bandwidth far exceeds inter-node

