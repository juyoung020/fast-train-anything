# Increment a flag value per call (generation) and alternate scratch by flag%N, removing buffer init/cleanup phases (`epoch-flag-double-buffer`)

- Category: `launch-sync`
- Bottleneck: `latency-bound`, `launch-overhead`
- Repositories: 1

Also known as: Raise the flag value by 1 per call (generation) and alternate scratch with flag%N to remove buffer init/cleanup steps

## Cases

### [microsoft/mscclpp](../../analyses/microsoft__mscclpp.md)

- Evidence: [src/ext/collectives/allreduce/allreduce_allpair_packet.cu · allreduceAllPairs](https://github.com/microsoft/mscclpp/blob/800fd558a18ad3229493366be5edf5509806f098/src/ext/collectives/allreduce/allreduce_allpair_packet.cu)
- Use in training: For GPU-to-GPU exchange buffers called repeatedly, write a generation number along with the data to remove a memset every step
- Pitfalls: Flag state must live in device memory so the generation carries on under CUDA Graph replay too

```
uint32_t flag = ((uint32_t*)flags)[blockIdx.x];
size_t scratchBaseOffset = (flag % numScratchBuff) ? (scratchBufferSize / numScratchBuff) : 0;
memoryChannels[warpId].putPackets<LL8Packet>(scratchOffset, ..., flag);
uint32_t val = dstPkt[idx].read(flag, -1);
((uint32_t*)flags)[blockIdx.x] = flag + 1;
```

