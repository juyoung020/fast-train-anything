# verify times per-call cost and refuses enable if Rust is slower (only --force bypasses) (`per-call-speed-enable-guard`)

- Category: `measurement`
- Bottleneck: `launch-overhead`
- Repositories: 1

Also known as: verify times each call and refuses enable if Rust is slower (only --force bypasses)

## Cases

### [EL4CTEO/fast-anything](../../analyses/EL4CTEO__fast-anything.md)

- Evidence: [src/pipeline.rs · slower per call in Rust](https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/pipeline.rs)
- Use in training: Keep a kernel port off if launch/sync overhead makes it slower
- Pitfalls: default strategy is to port the outermost loop so the boundary is crossed only once

