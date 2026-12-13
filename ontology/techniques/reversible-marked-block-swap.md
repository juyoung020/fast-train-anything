# Swap functions by appending a marked block to the end of the original module (`reversible-marked-block-swap`)

- Category: `verification`
- Bottleneck: `developer-time`
- Repositories: 2

Also known as: Replace the function by appending a marked block to the end of the original module; disable restores byte-exact (BOM kept); FAST_ANYTHING_DISABLE=1 runs the original once / enable inserts one marker block into the original file to rebind the function to Rust; disable restores byte-for-byte; writes an audit log (audit.jsonl)

## Cases

### [EL4CTEO/fast-anything](../../analyses/EL4CTEO__fast-anything.md)

- Evidence: [src/python.rs · enable / shim](https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/python.rs)
- Use in training: Insert the optimized path without modifying original code and turn it off with one env var
- Pitfalls: do not edit the original function directly

### [erkamyaman/rust-anything](../../analyses/erkamyaman__rust-anything.md)

- Evidence: [src/enable.rs · enable / disable](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/enable.rs), [src/audit.rs · audit.jsonl](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/audit.rs)
- Use in training: Ship the optimized path as default without flags, but allow reverting to the original path with a single env var
- Pitfalls: Refused if gate not passed or records mismatch; --force is shown in the verdict

