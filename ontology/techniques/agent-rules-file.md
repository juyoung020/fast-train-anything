# Accumulate user corrections as one-sentence rules in rust/RULES.md included in every agent prompt; on stall detection stop and ask the user (`agent-rules-file`)

- Category: `verification`
- Bottleneck: `correctness-risk`, `developer-time`
- Repositories: 1

Also known as: Accumulate user corrections as one-sentence rules in rust/RULES.md included in every agent prompt; on stall detection, stop and ask the user

## Cases

### [erkamyaman/rust-anything](../../analyses/erkamyaman__rust-anything.md)

- Evidence: [src/rules.rs · add / load](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/rules.rs), [skills/rust-anything/SKILL.md · Never loosen a verdict to turn it green](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/skills/rust-anything/SKILL.md)
- Use in training: In training optimization sessions, persist user-stated rules (e.g. FP32 allowed, determinism required) to a file and apply them to later kernels
- Pitfalls: trend.stalled: stop editing if 3 consecutive port.rs changes add zero passing cases

