# Run original and port side by side, return the original result and journal only mismatches (MODE=old/shadow/new, per-unit kill switch) (`shadow-dual-run`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Run original and port side by side, return the original result and journal only mismatches (MODE=old|shadow|new, per-unit kill switch)

## Cases

### [erkamyaman/rust-anything](../../analyses/erkamyaman__rust-anything.md)

- Evidence: [src/shadow.rs · shadow (sample, until, side_effects)](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/shadow.rs)
- Use in training: During real training runs, shadow the new kernel on sampled steps and collect errors in a journal
- Pitfalls: No shadow for PHP, C#, PowerShell, Swift
- Pitfalls: C shadow always returns the original result, no switch

