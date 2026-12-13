# Keep a failure ledger (rejection reason + reopen condition) (`negative-result-ledger`)

- Category: `measurement`
- Bottleneck: `developer-time`
- Repositories: 1

Also known as: Maintain a failure ledger (rejection reason + reopen condition)

## Cases

### [JustVugg/colibri](../../analyses/JustVugg__colibri.md)

- Evidence: [docs/experiments/glm52-decode-failure-ledger-2026-07-31.md · Rejected or quarantined directions](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/docs/experiments/glm52-decode-failure-ledger-2026-07-31.md)
- Use in training: Record failed training optimization attempts with numbers, causes and reopen conditions to avoid repeating mistakes.

