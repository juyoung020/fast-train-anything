# MoE 전문가 루프를 grouped GEMM 한 커널로, 토큰 재배치를 프롤로그·에필로그에 융합 (`fused-moe-grouped-gemm-permute`)

- 분류: `kernel-fusion`
- 병목: `launch-overhead`, `load-imbalance`, `memory-roundtrip`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [unslothai/unsloth](../../analyses/unslothai__unsloth.md)

- 근거: [unsloth/kernels/moe/grouped_gemm/kernels/forward.py · _grouped_gemm_forward_kernel (PERMUTE_X, PERMUTE_Y, USE_TMA_LOAD_W)](https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/moe/grouped_gemm/kernels/forward.py), [unsloth/kernels/moe/README.md · Optimizations](https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/moe/README.md)
- 학습에 쓰는 법: MoE 파인튜닝에서 전문가별 for 루프·gather/scatter 복사를 없앤다
- 함정: TMA 로드는 순열을 못 하므로 X 를 TMA 로 읽으면 PERMUTE_X 불가
- 함정: 순·역전파 grouped GEMM 6개마다 설정이 따로 필요해 autotune 권장

```
PERMUTE_X: tl.constexpr = False,  # gather X rows by routing
PERMUTE_Y: tl.constexpr = False,  # scatter Y rows by routing
FUSE_MUL_POST: tl.constexpr = False,  # multiply topk weight after gemm
USE_TMA_LOAD_W: tl.constexpr = False,  # TMA load for W
w_desc = tl.make_tensor_descriptor(..., block_shape = [1, BLOCK_SIZE_N, BLOCK_SIZE_K])
```

