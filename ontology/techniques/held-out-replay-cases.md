# Hide every 5th recorded call (k%5==4) from the agent and replay only at verify; on failure mask values as '(held out) f(...)' (`held-out-replay-cases`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 2

Also known as: Hide every 5th recorded call (k%5==4) from the agent and replay only at verify; on failure values are masked as '(held out) f(…)' / gate additionally checks cases the port never saw via fresh-seed inputs, single-point mutations of recorded inputs and class-state re-exploration

## Cases

### [EL4CTEO/fast-anything](../../analyses/EL4CTEO__fast-anything.md)

- Evidence: [src/backend.rs · held / redact_held_out](https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/backend.rs)
- Use in training: Withhold part of the validation inputs so the agent cannot special-case the kernel to recorded values
- Pitfalls: under 5 recordings means 0 holdout — prints a warning (no_holdout_warning)

```
/// Every 5th recorded call is held out.
fn held(k: usize) -> bool {
    k % 5 == 4
}
```

### [erkamyaman/rust-anything](../../analyses/erkamyaman__rust-anything.md)

- Evidence: [src/gate.rs · held-out check (held_out_cases, held_out_seed)](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/gate.rs)
- Use in training: Don't validate kernel ports on recorded inputs alone; draw fresh-seed observations/states to filter overfit ports (hard-coded recorded values)
- Pitfalls: Applies only to TS/JS napi and Python PyO3; other languages skipped with a note

