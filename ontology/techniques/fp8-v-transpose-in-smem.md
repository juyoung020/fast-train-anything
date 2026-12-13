# FP8 wgmma supports K-major only: transpose V in smem via LDSM.T, byte permute, STSM, and permute P in registers (`fp8-v-transpose-in-smem`)

- Category: `tensor-cores`
- Bottleneck: `tensor-core-underuse`
- Repositories: 1

Also known as: FP8 wgmma supports only K-major -> transpose V in smem via LDSM.T, byte permute and STSM; permute P in registers

## Cases

### [Dao-AILab/flash-attention](../../analyses/Dao-AILab__flash-attention.md)

- Evidence: [hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp · Transpose_V / permute_Cregs_fp8 / permute_Aregs_fp8](https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp)
- Use in training: Trick for meeting operand-major requirements in FP8 training kernels via smem transpose
- Pitfalls: For FP8 the PV GEMM must be RS (register A) (static_assert)

```
// Faster to have 2 LDSM.T, byte permute, STSM for better ILP
if constexpr (Is_FP8 && !V_colmajor) { flash::permute_Cregs_fp8(tSrS); }
```

