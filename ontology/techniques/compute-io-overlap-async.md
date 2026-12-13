# Launch GPU compute asynchronously while the host writes the previous result to disk (hide output post-processing behind compute) (`compute-io-overlap-async`)

- Category: `postprocessing-reduction`
- Bottleneck: `gpu-idle`, `host-sync`, `postprocessing-cost`
- Repositories: 1

Also known as: Launch GPU compute asynchronously and meanwhile have the host write the previous result to disk (hide output post-processing behind compute)

## Cases

### [NVIDIA/accelerated-computing-hub](../../analyses/NVIDIA__accelerated-computing-hub.md)

- Evidence: [tutorials/cuda-cpp/notebooks/02.04-Pinned-Memory/Solutions/compute-io-overlap.cpp · main (thrust::copy -> simulate 500 times async -> ach::store -> cudaDeviceSynchronize)](https://github.com/NVIDIA/accelerated-computing-hub/blob/bb3d1dbc6bda28922afe3a4dfe56b75b23df7857/tutorials/cuda-cpp/notebooks/02.04-Pinned-Memory/Solutions/compute-io-overlap.cpp)
- Use in training: Hide logging, checkpoint and video saving of the previous result behind GPU compute during sim rollouts
- Pitfalls: If the host buffer is pageable, the copy synchronizes and overlap breaks - pinned buffers and streams are needed (chapter 02.04)

```
thrust::copy(d_prev.begin(), d_prev.end(), h_prev.begin());
for (int compute_step = 0; compute_step < compute_steps; compute_step++) {
  simulate(width, height, d_prev, d_next);   // cub::DeviceTransform, async
  d_prev.swap(d_next);
}
ach::store(write_step, height, width, h_prev);   // host I/O while the GPU computes
cudaDeviceSynchronize();
```

