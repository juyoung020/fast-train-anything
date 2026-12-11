# FP8 wgmma 는 K-major 만 지원 → V 를 smem 에서 LDSM.T·바이트 퍼뮤트·STSM 으로 전치, P 레지스터 퍼뮤트 (`fp8-v-transpose-in-smem`)

- 분류: `tensor-cores`
- 병목: `tensor-core-underuse`
- 사용 저장소: 1개

## 사례

### [Dao-AILab/flash-attention](../../analyses/Dao-AILab__flash-attention.md)

- 근거: [hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp · Transpose_V / permute_Cregs_fp8 / permute_Aregs_fp8](https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp)
- 학습에 쓰는 법: FP8 학습 커널에서 연산자 메이저 요구를 smem 전치로 맞추는 요령
- 함정: FP8 은 PV GEMM 이 RS(레지스터 A) 여야 함(static_assert)

```
// Faster to have 2 LDSM.T, byte permute, STSM for better ILP
if constexpr (Is_FP8 && !V_colmajor) { flash::permute_Cregs_fp8(tSrS); }
```

