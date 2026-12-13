# Large state: one warp per entity (`warp-per-entity`)

- Category: `kernel-structure`
- Bottleneck: `latency-bound`, `low-occupancy`, `register-pressure`
- Repositories: 2

Also known as: In GPU mode one warp per lidar system call, BVH traversal with one ray per lane / One warp per trajectory for large states (opt-in)

## Cases

### [ECLIPSE-AI4Science/gradsolve](../../analyses/ECLIPSE-AI4Science__gradsolve.md)

- Evidence: [gradsolve/cuda/cuda_rodas5p.py · build(layout='warp')](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/cuda_rodas5p.py), [gradsolve/cuda/kernels/rodas5p_warp_block.cu.in · WarpShared](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/kernels/rodas5p_warp_block.cu.in)
- Use in training: When state is too large for registers, 32 lanes share one entity.
- Pitfalls: opt-in spike stage

### [Emerge-Lab/gpudrive](../../analyses/Emerge-Lab__gpudrive.md)

- Evidence: [src/sim.cpp · lidarSystem](https://github.com/Emerge-Lab/gpudrive/blob/aa48a431ed127a37610cc2176db30ec73d0c55df/src/sim.cpp)
- Use in training: Split per-agent internal parallel work (rays, sensor samples) across warp lanes
- Pitfalls: same source is a sequential loop in CPU mode — both paths kept via

```
#ifdef MADRONA_GPU_MODE
  int32_t idx = threadIdx.x % 32;
  while (idx < consts::numLidarSamples) { traceRay(idx, ...); idx += 32; }
#else
  for (CountT i = 0; i < consts::numLidarSamples; i++) traceRay(i, ...);
```

