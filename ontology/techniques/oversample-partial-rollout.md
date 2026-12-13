# Oversample more groups than needed, abort the rest once enough finish, save prefixes to continue in the next rollout (`oversample-partial-rollout`)

- Category: `async-pipelining`
- Bottleneck: `gpu-idle`, `straggler`, `tail-latency`
- Repositories: 1

Also known as: Oversample more groups than the target, abort the rest once completed groups fill up, and store prefixes to continue generating in the next rollout

## Cases

### [THUDM/slime](../../analyses/THUDM__slime.md)

- Evidence: [docs/en/advanced/rollout-scheduling.md · What partial rollout saves (--partial-rollout, --over-sampling-batch-size)](https://github.com/THUDM/slime/blob/8ec3d9edd9d19ac08e989770dad502f9e3d4db89/docs/en/advanced/rollout-scheduling.md)
- Use in training: Cut the tail where the whole batch waits on one slow group, without discarding the tokens already generated
- Pitfalls: Responses generated with several versions need importance ratios computed from the per-token log-probability of the actual generating policy
- Pitfalls: Prefix loss masking reduces the training signal and does not restore fully on-policy
- Pitfalls: Without oversampling slack there is almost no partial work to store

```
q(y|x) = prod_{t<=k} q_{v0}(y_t|...) * prod_{t>k} q_{v1}(y_t|...)
--mask-offpolicy-in-partial-rollout sets loss masks of an existing prefix to zero on continuation
```

