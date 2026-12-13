# Build chain tables as a balanced incomplete block design (BIBD) so a failed SSD's read traffic spreads 1/(n-1) over all others (solved by integer programming) (`recovery-traffic-spread-chain-placement`)

- Category: `problem-structure`
- Bottleneck: `load-imbalance`, `straggler`
- Repositories: 1

Also known as: Build chain tables as a balanced incomplete block design (BIBD) so if one SSD dies its read traffic spreads 1/(n-1) to all other SSDs (solved by integer programming)

## Cases

### [deepseek-ai/3FS](../../analyses/deepseek-ai__3FS.md)

- Evidence: [docs/design_notes.md · Balanced traffic during recovery](https://github.com/deepseek-ai/3FS/blob/e23f2af4a0c39a4270888737a35a7327a5e59a5d/docs/design_notes.md)
- Use in training: Design replica placement so dataloader throughput does not drop during failures.

