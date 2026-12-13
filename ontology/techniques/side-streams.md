# Independent stages on parallel streams (`side-streams`)

- Category: `launch-sync`
- Bottleneck: `communication`, `gpu-idle`, `low-occupancy`, `pcie-transfer`
- Repositories: 4

Also known as: Basic and advanced stream examples (overlapping async copies with kernels, event dependencies) / Dedicated NCCL stream plus event waits to overlap gradient communication with the compute stream / Launch the weight-gradient (dW) GEMM of backprop on an auxiliary stream to overlap with the dX computation / Return a second stream only while capturing so independent stages fork and join (side_stream)

## Cases

### [Infatoshi/cuda-course](../../analyses/Infatoshi__cuda-course.md)

- Evidence: [05_Writing_your_First_Kernels/05 Streams/02_stream_advanced.cu · streams and events](https://github.com/Infatoshi/cuda-course/blob/79681bfd003d403170dd93c0436c6f2a45cb390f/05_Writing_your_First_Kernels/05 Streams/02_stream_advanced.cu)
- Use in training: Intro to overlapping rollout copies with training kernels

### [PufferAI/PufferLib](../../analyses/PufferAI__PufferLib.md)

- Evidence: [src/algo.cu · puf_mm_tn_async_after, puf_dw_join](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/algo.cu)
- Use in training: In small-MLP training, fill GPU idle time with dW/dX parallelism
- Pitfalls: Per-layer dW buffers must not overlap, join before the optimizer

```
cudaEventRecord(g_main_ready, main_stream);
cudaStreamWaitEvent(g_dw_stream, g_main_ready, 0);
puf_mm_tn(a, b, out, g_dw_stream);
```

### [google-deepmind/mujoco_warp](../../analyses/google-deepmind__mujoco_warp.md)

- Evidence: [mujoco_warp/_src/warp_util.py · side_stream](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/warp_util.py)
- Use in training: Launch two small kernels in parallel inside the graph to reduce SM idle

### [karpathy/llm.c](../../analyses/karpathy__llm.c.md)

- Evidence: [llmc/zero.cuh · nccl_stream / compute_nccl_sync](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/zero.cuh)
- Use in training: Send gradients of layers whose backward is done on the comm stream, overlapping with the next layer's backward.

