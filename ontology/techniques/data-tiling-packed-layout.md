# Pack matmul operands into contiguous M0xK0 / N0xK0 tiles (mmt4d) so the microkernel does only sequential vld1q (`data-tiling-packed-layout`)

- Category: `memory-layout`
- Bottleneck: `cache-miss`, `memory-bandwidth`, `preprocessing-cost`
- Repositories: 2

Also known as: Copy and transpose-pack B into STRIDEN x STRIDEK aligned panels (PanelB, 16-float aligned) so the kernel reads contiguously, pre-packing constant weights / Repack matmul operands into contiguous M0×K0 / N0×K0 tiles (mmt4d) so the microkernel only does sequential vld1q, propagating layout across the graph to remove repacks

## Cases

### [iree-org/iree](../../analyses/iree-org__iree.md)

- Evidence: [runtime/src/iree/builtins/ukernel/arch/arm_64/mmt4d_arm_64_base.c · iree_uk_mmt4d_tile_f32f32f32_1x8x1_to_8x8x1_arm_64](https://github.com/iree-org/iree/blob/d7527a5cff72bee3e268349bf6a2d6a28a01e428/runtime/src/iree/builtins/ukernel/arch/arm_64/mmt4d_arm_64_base.c)
- Use in training: Relayout policy weights of CPU inference workers into tiles once at startup, not every step
- Pitfalls: Weights that are compile-time constants pack once (zero preprocessing cost); activations pay pack/unpack, so layout must be kept between consecutive matmuls to win

```
IREE_UK_UNROLL for (int i = 0; i < 2; ++i) {
  rhs[i] = vld1q_f32(rhs_ptr + 4 * i);   // N0=8 contiguous
}
lhs[i] = vld1q_f32(lhs_ptr + 4 * i);     // M0 contiguous
lhs_ptr += M0;
```

### [microsoft/onnxruntime](../../analyses/microsoft__onnxruntime.md)

- Evidence: [onnxruntime/core/mlas/lib/sgemm.cpp · MlasSgemmCopyPackB / MlasSgemmTransposePackB / MlasGemmPackB](https://github.com/microsoft/onnxruntime/blob/f10bb94f27576067e79483470d63ffd8eaabc1df/onnxruntime/core/mlas/lib/sgemm.cpp)
- Use in training: Pack the fixed policy weights of CPU workers once at load time
- Pitfalls: Packing on every call is costly at small M - pack constant weights once at session creation

```
float PanelA[MLAS_SGEMM_TRANSA_ROWS * MLAS_SGEMM_STRIDEK];
MLAS_DECLSPEC_ALIGN(float PanelB[MLAS_SGEMM_STRIDEN * MLAS_SGEMM_STRIDEK], 16 * sizeof(float));
MlasSgemmTransposePackBNx4<16>(&D[0], &b[0], ldb);
```

