# Gate fails when a case in known-failures.txt starts passing (requires deleting the line); the list only shrinks (`known-failures-ratchet`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: gate fails when a case in known-failures.txt starts passing (requires deleting the line) — the list only shrinks

## Cases

### [erkamyaman/rust-anything](../../analyses/erkamyaman__rust-anything.md)

- Evidence: [src/known_failures.rs · known-failures handling](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/known_failures.rs)
- Use in training: When landing a large kernel function by function, manage remaining mismatches as a shrink-only ratchet
- Pitfalls: Adding new entries requires user approval via --accept-known-failures N

