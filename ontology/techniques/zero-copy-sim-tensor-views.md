# Expose PhysX GPU buffers (cuda_rigid_body_data etc.) as torch tensor views for zero-copy read/write (`zero-copy-sim-tensor-views`)

- Category: `gpu-residency`
- Bottleneck: `host-sync`, `memory-roundtrip`, `pcie-transfer`
- Repositories: 1

## Cases

### [haosulab/ManiSkill](../../analyses/haosulab__ManiSkill.md)

- Evidence: [mani_skill/envs/scene.py · ManiSkillScene._setup (self.px.cuda_rigid_body_data.torch())](https://github.com/haosulab/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/envs/scene.py), [mani_skill/envs/scene.py · get_pairwise_contact_impulses (query.cuda_impulses.torch())](https://github.com/haosulab/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/envs/scene.py)
- Use in training: Compute observations/rewards with torch ops directly on sim memory, no CPU round trip
- Pitfalls: Views are overwritten on the next fetch, so clone to keep

```
self.px.cuda_rigid_body_data.torch()[:, 7:] = torch.zeros_like(...)
pairwise_contact_impulses = query.cuda_impulses.torch().clone()
```

