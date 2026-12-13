# Master only decides object placement (replica descriptors); bytes move directly between clients' registered buffers, no central server on the data path (`control-data-plane-split`)

- Category: `data-pipeline`
- Bottleneck: `network-bandwidth`, `serialization`
- Repositories: 1

Also known as: Master only decides object placement (replica descriptors); clients transfer bytes directly between registered buffers — no central server on the data path

## Cases

### [kvcache-ai/Mooncake](../../analyses/kvcache-ai__Mooncake.md)

- Evidence: [docs/source/design/architecture.md · Mooncake Store (Master Service does not relay object bytes)](https://github.com/kvcache-ai/Mooncake/blob/b5e7c879815b694bc5862431e23d895c112516e0/docs/source/design/architecture.md)
- Use in training: Move checkpoints and replay data directly between workers without routing through a central server

