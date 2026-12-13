# 2DH all-to-all: gather within a node (NVLink) first, then one large message across nodes (`hierarchical-2d-all-to-all`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `network-bandwidth`
- Repositories: 1

Also known as: 2DH all-to-all - gather first within a node (NVLink) and then send inter-node as one large message

## Cases

### [microsoft/Tutel](../../analyses/microsoft__Tutel.md)

- Evidence: [tutel/impls/communicate.py · use_2dh / local_size](https://github.com/microsoft/Tutel/blob/f6610fd55b6b694ad9f033306b87cf37468f87c3/tutel/impls/communicate.py)
- Use in training: Reduces many small messages in EP at hundreds of GPUs or more.
- Pitfalls: nproc_per_node must equal the node's actual GPU count, and it only pays off at large scale

