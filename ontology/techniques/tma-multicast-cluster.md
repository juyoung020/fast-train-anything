# Read shared A/B tiles once via TMA multicast within a thread block cluster (`tma-multicast-cluster`)

- Category: `async-pipelining`
- Bottleneck: `memory-bandwidth`
- Repositories: 4

Also known as: 2-CTA cluster (cta_group::2) MMA and warpgroup parallelism / Cluster 1x2/2x1 TMA multicast, disabled at 1 wave or less / Read the same A/B tiles only once inside a thread-block cluster via TMA multicast / TMA descriptor prefetch and cluster multicast loads

## Cases

### [HazyResearch/ThunderKittens](../../analyses/HazyResearch__ThunderKittens.md)

- Evidence: [kernels/gemm/educational_b200/level_09.cu · Level 09](https://github.com/HazyResearch/ThunderKittens/blob/67845f5fa48d05343dbbc1ba1403f11061f08d2d/kernels/gemm/educational_b200/level_09.cu)
- Effect: claim: 1050 → 1285 TFLOPs; source: kernels/gemm/educational_b200/README.md; conditions: B200 4096^3
- Use in training: On Blackwell two SMs share one MMA, halving input loads

### [NVIDIA/cutlass](../../analyses/NVIDIA__cutlass.md)

- Evidence: [include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp · prefetch_tma_descriptor / mcast_mask_a](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp), [examples/cute/tutorial/blackwell/03_mma_tma_multicast_sm100.cu · multicast example](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/examples/cute/tutorial/blackwell/03_mma_tma_multicast_sm100.cu)
- Use in training: Neighboring CTAs using the same A row block share a single load without L2 round-trips
- Pitfalls: A large cluster size reduces scheduling flexibility and may leave some SMs idle

```
cute::prefetch_tma_descriptor(mainloop_params.tma_load_a.get_tma_descriptor());
copy(mainloop_params.tma_load_a.with(*tma_barrier, mcast_mask_a), ...);  // to several CTAs in the cluster at once
```

### [deepseek-ai/DeepGEMM](../../analyses/deepseek-ai__DeepGEMM.md)

- Evidence: [csrc/jit_kernels/heuristics/sm90.hpp · disable_multicast / cluster_m, cluster_n loop](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/heuristics/sm90.hpp)
- Use in training: Use multicast only for large GEMMs

### [pranjalssh/fast.cu](../../analyses/pranjalssh__fast.cu.md)

- Evidence: [h100/matmul/matmul_12.cuh · load_async_multicast / arrive_cluster (mapa.shared::cluster)](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_12.cuh)
- Use in training: In large-batch GEMM where several SMs read the same weight tile, cut L2->SM traffic by the cluster size
- Pitfalls: The empty barrier arrival count is num_consumers*CLUSTERS - all consumers of the other CTAs must release before reuse

```
"cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster"
...
"mapa.shared::cluster.u32  remAddr32, %0, %1;\n"
"mbarrier.arrive.shared::cluster.b64  _, [remAddr32], %2;\n"
```

