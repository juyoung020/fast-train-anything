# Presize PhysX GPU memory (contact/pair buffer capacity) per task via sim_config (`gpu-memory-presizing`)

- Category: `memory-layout`
- Bottleneck: `correctness-risk`, `memory-capacity`
- Repositories: 1

Also known as: Preset PhysX GPU memory config (contact/pair buffer capacity) per task via sim_config

## Cases

### [haosulab/ManiSkill](../../analyses/haosulab__ManiSkill.md)

- Evidence: [mani_skill/envs/sapien_env.py · physx.set_gpu_memory_config(**gpu_mem_config)](https://github.com/haosulab/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/envs/sapien_env.py)
- Use in training: Grow contact buffers per task when scaling env count
- Pitfalls: Too small drops contacts (PhysX warning), too large wastes memory

