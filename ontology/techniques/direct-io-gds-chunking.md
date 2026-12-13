# Tune GDS (GPUDirect Storage) read chunks of 2MB and O_DIRECT 4KB alignment to powers of two (`direct-io-gds-chunking`)

- Category: `data-pipeline`
- Bottleneck: `dataloader-stall`, `pcie-transfer`
- Repositories: 1

Also known as: Tune GDS (GPUDirect Storage) read chunk to 2MB and O_DIRECT alignment to 4KB as powers of two

## Cases

### [NVIDIA/DALI](../../analyses/NVIDIA__DALI.md)

- Evidence: [docs/advanced_topics_performance_tuning.rst · Readers fine-tuning (DALI_GDS_CHUNK_SIZE, DALI_ODIRECT_ALIGNMENT)](https://github.com/NVIDIA/DALI/blob/f0763b404c0dcc223d2e4c23c298ee9b489251f0/docs/advanced_topics_performance_tuning.rst)
- Use in training: Read large numpy datasets with O_DIRECT/GDS that bypass the page cache
- Pitfalls: The optimal value depends on the file system and GDS version

