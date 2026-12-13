# Parallel reads from a second NVMe copy (`multi-disk-mirror-read`)

- Category: `data-pipeline`
- Bottleneck: `memory-bandwidth`
- Repositories: 1

## Cases

### [JustVugg/colibri](../../analyses/JustVugg__colibri.md)

- Evidence: [README.md · COLI_MODEL_MIRROR](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/README.md)
- Effect: claim: +37.5% decode; source: README.md; conditions: 2 NVMe drives on independent controllers
- Use in training: For large-dataset streaming training, put copies on disks on different controllers and split reads.

