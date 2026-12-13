# Defer dependency-stalling register shuffles until after other memory requests are issued to hide latency (`deferred-register-shuffle`)

- Category: `registers-occupancy`
- Bottleneck: `latency-bound`, `memory-roundtrip`
- Repositories: 1

Also known as: Hide latency by deferring register shuffles that cause dependency stalls until after other memory requests are issued

## Cases

### [NVIDIA/nccl](../../analyses/NVIDIA__nccl.md)

- Evidence: [src/device/prims_ll128.h · loadRegsBegin / loadRegsFinish](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/prims_ll128.h)
- Use in training: In kernels, split load -> shuffle -> compute into two stages that issue loads first, to hide memory latency

```
/* The point of splitting into two phases is to defer that shuffle,
 * which incurs a dependency stall, until after other memops are launched */
// By deferring register shuffle here we've overlapped spinning on first
// peer's data with memory loads of src data.
```

