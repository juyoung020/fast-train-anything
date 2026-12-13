# Store the original source hash (sha256) at record time in state.json; on change warn stale and fail enable/check (`source-fingerprint-staleness`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Store the original source hash (sha256) at record time in state.json; if it changes, warn stale and fail enable/check

## Cases

### [EL4CTEO/fast-anything](../../analyses/EL4CTEO__fast-anything.md)

- Evidence: [src/state.rs · Ctx::stale](https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/state.rs), [src/sha256.rs · sha256](https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/sha256.rs)
- Use in training: Mark previous recordings and kernel validation invalid when the original env code changes

