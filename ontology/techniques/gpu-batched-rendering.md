# Render all env cameras at once with GPU batched rendering (SAPIEN raster), poses linked by GPU indices (`gpu-batched-rendering`)

- Category: `postprocessing-reduction`
- Bottleneck: `gpu-idle`, `pcie-transfer`, `postprocessing-cost`
- Repositories: 1

Also known as: Render all envs' cameras at once via GPU batch rendering (SAPIEN raster), poses linked by GPU index

## Cases

### [haosulab/ManiSkill](../../analyses/haosulab__ManiSkill.md)

- Evidence: [mani_skill/envs/scene.py · _sapien_update_render (_setup_gpu_rendering, set_gpu_pose_batch_index)](https://github.com/haosulab/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/envs/scene.py)
- Effect: claim: RGBD+segmentation 30,000+ FPS; source: README.md; conditions: RTX 4090, conditions unspecified
- Use in training: In pixel-observation RL, finish render→observation tensors on GPU
- Pitfalls: No ray-tracing parallel mode (raster only); quality difference vs Isaac Lab documented

