# Pass communication connections into kernels as device handles and call put/signal/wait inside the kernel (compute and communication in one kernel) (`device-side-channel-primitives`)

- Category: `kernel-fusion`
- Bottleneck: `communication`, `host-sync`, `launch-overhead`
- Repositories: 1

Also known as: Pass communication connections to kernels as device handles and call put/signal/wait inside the kernel (compute and communication in one kernel)

## Cases

### [microsoft/mscclpp](../../analyses/microsoft__mscclpp.md)

- Evidence: [include/mscclpp/memory_channel_device.hpp · MemoryChannelDeviceHandle](https://github.com/microsoft/mscclpp/blob/800fd558a18ad3229493366be5edf5509806f098/include/mscclpp/memory_channel_device.hpp), [include/mscclpp/port_channel_device.hpp · PortChannelDeviceHandle::put / signal / wait](https://github.com/microsoft/mscclpp/blob/800fd558a18ad3229493366be5edf5509806f098/include/mscclpp/port_channel_device.hpp), [README.md · On-GPU Communication Interfaces Channels](https://github.com/microsoft/mscclpp/blob/800fd558a18ad3229493366be5edf5509806f098/README.md)
- Use in training: In multi-GPU sim and training, put directly to a neighbor GPU at the end of the compute kernel to remove kernel boundaries and host synchronization
- Pitfalls: PortChannel goes through a host proxy (FIFO), MemoryChannel does direct NVLink/xGMI load/store - latency differs by path

```
__global__ void gpuKernel() {
  // Only one thread is needed for this method.
  channel.put(/*dstOffset=*/ 0, /*srcOffset=*/ 0, /*size=*/ 1024);
}
__device__ void barrier() { channel.signal(); channel.flush(); channel.wait(); }
```

