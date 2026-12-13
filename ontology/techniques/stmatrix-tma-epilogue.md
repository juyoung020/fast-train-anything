# Write accumulators to padded shared memory with stmatrix, then TMA bulk store (`stmatrix-tma-epilogue`)

- Category: `memory-layout`
- Bottleneck: `host-sync`, `memory-bandwidth`, `uncoalesced-access`
- Repositories: 1

Also known as: Write the accumulators with stmatrix into padded shared memory and do a bulk TMA store

## Cases

### [pranjalssh/fast.cu](../../analyses/pranjalssh__fast.cu.md)

- Evidence: [h100/matmul/matmul_12.cuh · stmatrix.sync.aligned.m8n8.x4.trans / store_async](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_12.cuh)
- Use in training: Change the epilogue of kernels with large outputs to register -> smem -> TMA to remove scattered per-thread stores
- Pitfalls: 8-element padding per consumer (B_WG_M+8) avoids bank conflicts
- Pitfalls: Only the warpgroup is synchronized with a named barrier (bar.sync id,128)

```
asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 [%0], {%1, %2, %3, %4};" ...);
asm volatile("bar.sync %0, 128;\n" ::"r"(wg_idx + 2) : "memory");
if (tid == 0) { store_async(&tensorMapC, block_sC, ...); asm volatile("cp.async.bulk.commit_group;"); }
```

