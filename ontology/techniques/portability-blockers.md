# Tag each hotspot with porting blockers (I/O, RNG, global state, entry-script location) and propagate helper blockers to callers (`portability-blockers`)

- Category: `diagnose`
- Bottleneck: `correctness-risk`, `developer-time`
- Repositories: 1

Also known as: Tag each hotspot with port blockers (I/O, RNG, global state, entry-script location) and propagate helper blockers to callers

## Cases

### [EL4CTEO/fast-anything](../../analyses/EL4CTEO__fast-anything.md)

- Evidence: [src/hotspot.rs · blockers / pass_on_helper_blockers / covered_by](https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/hotspot.rs)
- Use in training: Automatically flags that RNG/global-state-dependent functions in env code must be isolated before kernelization
- Pitfalls: functions wrapped by decorators like lru_cache are blocked (the port would replace the decorator)

