# Synchronize all body/joint state once per step as one gpu_apply_* batch and one gpu_fetch_* batch; assert on ordering violations (`batched-apply-fetch-once`)

- Category: `launch-sync`
- Bottleneck: `correctness-risk`, `host-sync`, `launch-overhead`
- Repositories: 1

Also known as: Sync all object/joint state with one gpu_apply_* batch and one gpu_fetch_* batch per step, asserting on order violations

## Cases

### [haosulab/ManiSkill](../../analyses/haosulab__ManiSkill.md)

- Evidence: [mani_skill/envs/scene.py · ManiSkillScene._gpu_apply_all](https://github.com/haosulab/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/envs/scene.py), [mani_skill/envs/scene.py · ManiSkillScene._gpu_fetch_all](https://github.com/haosulab/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/envs/scene.py)
- Use in training: Batch sync at step boundaries instead of per-object setters
- Pitfalls: apply again after apply without fetch is "undebuggable undefined behavior" (comment)
- Pitfalls: That fetch is skipped only when there are no static objects

```
assert not self._needs_fetch, "Once _gpu_apply_all is called, you must call _gpu_fetch_all before ..."
# fetch: "Should only be called at most once per simulation step"
```

