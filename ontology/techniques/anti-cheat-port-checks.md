# Gate rejects hardcoded recorded values, running the original or other programs, reading record files, fewer tests/asserts, unwrap/panic and excessive line counts (`anti-cheat-port-checks`)

- Category: `verification`
- Bottleneck: `correctness-risk`, `developer-time`
- Repositories: 1

Also known as: gate rejects hard-coded recorded values, running the original, running other programs, reading record files, fewer tests/asserts, unwrap/panic and excessive line counts

## Cases

### [erkamyaman/rust-anything](../../analyses/erkamyaman__rust-anything.md)

- Evidence: [src/gate.rs · recorded-literal check, test count comparison](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/gate.rs), [src/stdlib_copies.rs · detection of hand-written stdlib clones](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/stdlib_copies.rs)
- Use in training: Statically prevent agent-written kernels from embedding recorded reward tables or secretly calling the original Python
- Pitfalls: Exceptions only via '// recorded-literal: <reason>', '// INFALLIBLE: <reason>' comments, and their count shows in the verdict

