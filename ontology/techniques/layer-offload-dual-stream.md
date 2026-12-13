# Per-layer CPU offload: compute and load streams with events overlap layer i compute with layer i+1 upload and layer i-1 release, first block resident (`layer-offload-dual-stream`)

- Category: `async-pipelining`
- Bottleneck: `gpu-idle`, `memory-capacity`, `pcie-transfer`
- Repositories: 1

Also known as: Layer-level CPU offload - overlap uploading layer i+1 weights and releasing layer i-1 while computing layer i using a compute stream, 2 load streams and events, with the first block resident

## Cases

### [nunchux-ai/nunchaku](../../analyses/nunchux-ai__nunchaku.md)

- Evidence: [src/Module.h · LayerOffloadHelper::run](https://github.com/nunchux-ai/nunchaku/blob/302e0e97024ebd68688fe890e5df83731edf7b54/src/Module.h), [src/FluxModel.cpp · FluxModel::FluxModel (offload && i > 0)](https://github.com/nunchux-ai/nunchaku/blob/302e0e97024ebd68688fe890e5df83731edf7b54/src/FluxModel.cpp)
- Effect: claim: Keeps 2-3x speed at FLUX minimum memory of 4GiB; source: README.md; conditions: v0.1.4, 4-bit text encoder + per-layer offload
- Use in training: Stream the forward pass of models larger than VRAM (teacher models, large critics) layer by layer without GPU idle
- Pitfalls: On Windows WDDM stream submissions are coalesced and break the overlap, so a flush workaround (workaroundFlush) is needed
- Pitfalls: Submit the compute kernel first so it overlaps even without pinned memory

```
// issue compute kernels first so that we could still overlap compute and memcpy if memory is not pinned
{ CUDAStreamContext ctx(streamCompute->stream); waitEvent(eventLoadDone.get()); funcCompute(layer); ... }
{ CUDAStreamContext ctx(streamLoad->stream); waitEvent(eventComputeDone.get());
  if (layer - 1 > 0) funcUnload(layer - 1);
  if (layer + 1 < numLayers) funcLoad(layer + 1); ... }
```

