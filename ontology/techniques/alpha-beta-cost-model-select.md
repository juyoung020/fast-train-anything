# Estimate a cost function (latency + size/bandwidth) per protocol and pick the best per size range (`alpha-beta-cost-model-select`)

- Category: `algo-selection`
- Bottleneck: `communication`, `latency-bound`, `network-bandwidth`
- Repositories: 3

Also known as: Choose algorithm, protocol and channel count per message from a latency + bytes/bandwidth cost table / Estimate a performance function (latency + size/bandwidth) per protocol candidate and pick the best protocol per size range / Estimate comm time from NIC speed (sysfs) and NVLink presence to choose the overlap split

## Cases

### [ByteDance-Seed/Triton-distributed](../../analyses/ByteDance-Seed__Triton-distributed.md)

- Evidence: [python/triton_dist/kernels/nvidia/comm_perf_model.py · estimate_reduce_scatter_time_ms / get_nic_gbps_per_gpu](https://github.com/ByteDance-Seed/Triton-distributed/blob/5faca681ba50fd6ac5fc7e99db6b885cdd0add2b/python/triton_dist/kernels/nvidia/comm_perf_model.py), [python/triton_dist/kernels/nvidia/gemm_perf_model.py · gemm perf model](https://github.com/ByteDance-Seed/Triton-distributed/blob/5faca681ba50fd6ac5fc7e99db6b885cdd0add2b/python/triton_dist/kernels/nvidia/gemm_perf_model.py)
- Use in training: Choose overlap chunk size and SM split from a comm/GEMM time model.
- Pitfalls: Returns 0 if /sys/class/net/*/speed is unreadable - warning only

### [NVIDIA/nccl](../../analyses/NVIDIA__nccl.md)

- Evidence: [src/tuning/ring.cc · generalBandwidths / generalLatencies computation](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/tuning/ring.cc), [src/tuning/tuning.cc · cost table lookup](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/tuning/tuning.cc), [docs/contrib/architecture/learning/en/math-and-performance.md · estimated time = latency + bytes/effective bandwidth](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/docs/contrib/architecture/learning/en/math-and-performance.md)
- Use in training: For custom communication too (halo and replay sync), pick latency-type or bandwidth-type paths per size with alpha+n/beta
- Pitfalls: The user docs warn that forcing NCCL_ALGO/PROTO/MIN_CTAS may be good in one benchmark and bad elsewhere

```
float busBw = bw * comm->graphs[algo].nChannels;
if (proto == NCCL_PROTO_LL) busBw = std::min(llMaxBw, busBw * .5);
if (proto == NCCL_PROTO_LL128)
  busBw = std::min(busBw * (0.92 /*120.0/128.0*/), nChannels * perChMaxRingLL128Bw);
generalBandwidths[c][algo][proto] = busBw * comm->nRanks / nSteps;
generalLatencies[c][algo][proto] += (nSteps - nInterSteps) * intraLat + nInterSteps * interLat;
```

### [openucx/ucx](../../analyses/openucx__ucx.md)

- Evidence: [src/ucp/proto/proto_select.c · proto select](https://github.com/openucx/ucx/blob/b8816ba31116e947681a2259fb3398b00e59d4a9/src/ucp/proto/proto_select.c), [src/ucp/proto/proto_perf.c · ucp_proto_perf](https://github.com/openucx/ucx/blob/b8816ba31116e947681a2259fb3398b00e59d4a9/src/ucp/proto/proto_perf.c)
- Use in training: Choose the data-transfer path (copy/shared/zero-copy) from a table precomputed per size range

