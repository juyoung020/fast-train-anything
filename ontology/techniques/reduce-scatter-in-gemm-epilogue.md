# Write tile results directly to the owning rank's buffer from the GEMM epilogue (fused GEMM+ReduceScatter) (`reduce-scatter-in-gemm-epilogue`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `memory-roundtrip`
- Repositories: 1

Also known as: Write tile results directly to the target rank's buffer remotely in the GEMM epilogue (GEMM+ReduceScatter fusion)

## Cases

### [bytedance/flux](../../analyses/bytedance__flux.md)

- Evidence: [src/gemm_rs/epilogue_reduce_scatter.hpp · reduce scatter epilogue](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/src/gemm_rs/epilogue_reduce_scatter.hpp), [src/gemm_rs/epilogue_vectorized_reduce_scatter.hpp · vectorized reduce scatter epilogue](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/src/gemm_rs/epilogue_vectorized_reduce_scatter.hpp), [docs/design.md · MLP layer1: GEMM + ReduceScatter](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/docs/design.md)
- Effect: claim: GEMM+RS 17.664ms→5.730ms(L20, TP8); source: docs/performance.md; conditions: M=4096,K=12288,N=49152 fp16
- Use in training: Finish the reduce-scatter of TP's second GEMM (row-parallel) output in the epilogue without a separate NCCL call.
- Pitfalls: In Hopper persistent warp-specialized kernels, remote I/O in the epilogue creates long bubbles in the async TMA/MMA pipeline — Comet splits it into separate warps/CTAs (gather_rs_ctas) (design.md)
- Pitfalls: PCIe devices use a dedicated swizzle (threadblock_swizzle_pcie) and ring reduce, with topology-specific paths

