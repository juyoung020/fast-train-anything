# Unify ops making the same decision at the same precision (fp32), exact top-k instead of approximate, accepting slight efficiency loss (`exact-op-precision-consistency`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Unify operations that make the same decision at the same precision (fp32) and use exact top-k instead of approximate top-k - accept a small efficiency loss

## Cases

### [ref/anthropic](../../analyses/ref__anthropic-postmortem-topk.md)

- Evidence: [https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues · approximate top-k bug](https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues)
- Use in training: Before using approximate ops in RL sampling and evaluation paths, run comparison tests across batch sizes.
- Pitfalls: xla_allow_excess_precision defaults to true and raises only some operations to fp32
- Pitfalls: Approximate-operation errors appeared and disappeared with batch size, settings and debug tools - evaluations did not catch them

