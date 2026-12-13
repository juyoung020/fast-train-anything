# Deterministically rerun a suspicious step immediately and compare per-device intermediate checksums to pinpoint silent data corruption (SDC) devices within minutes (`sdc-deterministic-replay-checksum`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Deterministically re-run a step with suspicious metrics immediately and compare per-device intermediate checksums to pinpoint a device with silent data corruption (SDC) within minutes

## Cases

### [ref/google](../../analyses/ref__google.md)

- Evidence: [https://arxiv.org/abs/2507.06261 · split-phase SDC detection](https://arxiv.org/abs/2507.06261), [https://arxiv.org/abs/2312.11805 · Training Infrastructure: SDC](https://arxiv.org/abs/2312.11805)
- Effect: claim: ~0.25% of steps replayed, 6% genuine corruption; SDC every week or two at Gemini scale; source: https://arxiv.org/abs/2507.06261; conditions: Gemini 2.5/1.0 training
- Use in training: With deterministic training steps, tell hardware errors by re-running

