# Reorder MoE layer0 tiles along M and layer1 along N + horizontally fuse communication-only CTAs (Comet) (`moe-comm-gemm-reschedule-hfusion`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `load-imbalance`
- Repositories: 1

Also known as: Reorder tiles along M for MoE layer0 and N for layer1 + horizontally fuse communication-only CTAs (Comet)

## Cases

### [bytedance/flux](../../analyses/bytedance__flux.md)

- Evidence: [docs/design.md · Design of MoE kernels](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/docs/design.md), [docs/tuning_guide.md · GatherRSHParams(gather_rs_ctas=26)](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/docs/tuning_guide.md), [src/moe_gather_rs/epilogue_gather.hpp · gather epilogue](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/src/moe_gather_rs/epilogue_gather.hpp)
- Effect: claim: MoE layer0 4.702→1.146ms, layer1 10.452→1.863ms (H800, TP8, 32E top4); source: docs/performance.md; conditions: M=K=N=8192
- Use in training: Run MoE expert GEMMs and all-gather/scatter/reduce-scatter in one kernel, with the number of communication SMs as a tuning parameter.
- Pitfalls: Number of communication CTAs (gather_rs_ctas) must be tuned per shape and device (24-30 range ranks top)

```
* TopK=1 (1.87 ms): ... GatherRSHParams(gather_rs_ctas=26, n_dim=8192),
  tile_shape=(128,256,64), kernel_schedule=Cooperative
```

