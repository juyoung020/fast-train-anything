# Fix 6 held-out problem sizes before tuning and measure only after tuning to check overfitting (`frozen-holdout-sizes`)

- Category: `measurement`
- Bottleneck: `measurement-error`
- Repositories: 1

Also known as: Fix 6 held-out problem sizes before tuning and measure them only after tuning to check for overfitting

## Cases

### [dietmarwo/SQP-craft](../../analyses/dietmarwo__SQP-craft.md)

- Evidence: [docs/performance-30/RESULTS.md · All six held-out sizes were frozen before tuning](https://github.com/dietmarwo/SQP-craft/blob/912875425e277750b42ccba992d4561e8d4a0da2/docs/performance-30/RESULTS.md)
- Effect: claim: held-out 1.15x-1.45x; source: docs/performance-30/RESULTS.md; conditions: orbit 30/48, separable 96/192, restoration 48/96
- Use in training: Remeasure training speed optimizations with env counts and model sizes not used in tuning to confirm they are not fitted to one config.

