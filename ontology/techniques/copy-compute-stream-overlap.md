# Input copy, compute, output copy on 3 separate streams + events with depth 2 so the next iteration's H2D overlaps current compute (`copy-compute-stream-overlap`)

- Category: `gpu-residency`
- Bottleneck: `gpu-idle`, `host-sync`, `pcie-transfer`
- Repositories: 1

Also known as: Tie input copy, compute and output copy together with 3 separate streams + events, and with iteration depth 2 overlap the next iteration's H2D with the current compute

## Cases

### [NVIDIA/TensorRT](../../analyses/NVIDIA__TensorRT.md)

- Evidence: [samples/trtexecCommon/sampleInference.cpp · IterationBase (mDepth(1 + inference.overlap), mStream{input, compute, output}, query)](https://github.com/NVIDIA/TensorRT/blob/249202464db09fcc17661af1c51a7f9c282e94cd/samples/trtexecCommon/sampleInference.cpp)
- Use in training: In a CPU-sim -> GPU-training setup, overlap observation H2D, policy compute and action D2H with 3 streams and double buffering
- Pitfalls: Host buffers must be pinned memory to overlap

```
, mDepth(1 + inference.overlap)
, mStream{{TrtCudaStream{}, TrtCudaStream{computeStream}, TrtCudaStream{}}}
record(EventType::kINPUT_S, StreamType::kINPUT);
setInputData(false);
record(EventType::kINPUT_E, StreamType::kINPUT);
wait(EventType::kINPUT_E, StreamType::kCOMPUTE); // Wait for input DMA before compute
```

