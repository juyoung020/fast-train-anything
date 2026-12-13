# Traverse mma tiles within a warp in a row-wise zigzag (reuses register B fragments) (`serpentine-mma-order`)

- Category: `registers-occupancy`
- Bottleneck: `instruction-throughput`, `register-pressure`
- Repositories: 1

Also known as: Traverse mma tiles within a warp in a left-right zigzag per row (reuses register B fragments)

## Cases

### [Bruce-Lee-LY/cuda_hgemm](../../analyses/Bruce-Lee-LY__cuda_hgemm.md)

- Evidence: [src/mma/mma_async_stage3.cu · j_s = (i % 2) ? (WARP_ROW_TILES - j - 1) : j](https://github.com/Bruce-Lee-LY/cuda_hgemm/blob/0d26c2e4415ab0d0af5a6bfae301275c608d46b4/src/mma/mma_async_stage3.cu)
- Use in training: Zero-cost trick of zigzagging the outer-product loop order of register tiles
- Pitfalls: No published effect numbers - estimate: reusing the same B fragment back to back at row boundaries reduces register bank pressure and reloads

```
for (size_t j = 0; j < WARP_ROW_TILES; ++j) {
    size_t j_s = (i % 2) ? (WARP_ROW_TILES - j - 1) : j;
    HMMA16816(RC[i][j_s][0], RC[i][j_s][1], RA[..][i][0], ..., RB[..][j_s][0], RB[..][j_s][1], ...);
}
```

