# Split buffers into an NCCL_STEPS-slot FIFO with head/tail credits for a per-slice pipeline (`sliced-step-fifo-pipeline`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `memory-roundtrip`
- Repositories: 1

Also known as: Split the buffer into an NCCL_STEPS-slot FIFO and pipeline in slice units with head/tail credits

## Cases

### [NVIDIA/nccl](../../analyses/NVIDIA__nccl.md)

- Evidence: [src/device/prims_simple.h · Primitives<ProtoSimple<SlicePerChunk,StepPerSlice,Unroll>>::waitPeer / genericOp](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/prims_simple.h), [src/device/prims_ll128.h · waitSend / postSend (sendConnHeadCache)](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/prims_ll128.h)
- Use in training: Even hand-written GPU-to-GPU transfers overlap send, receive and reduction with a slotted ring buffer + credits
- Pitfalls: Slot count and buffer size (NCCL_BUFFSIZE) must be raised on high-latency networks to get bandwidth, but they consume GPU memory

```
while (sendConnHeadCache + NCCL_STEPS < sendConnHead + 1) {
  sendConnHeadCache = *sendConnHeadPtr;   // cache the remote head to reduce polling
...
__threadfence_system();   // on sm90+, publish tail after a system fence
*sendConnTailPtr = sendConnTail += 1;
```

