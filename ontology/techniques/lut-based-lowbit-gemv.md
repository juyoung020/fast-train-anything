# 입력 묶음 x 모든 코드북 항목 내적을 먼저 표(LUT)로 계산하고 출력은 코드로 표를 찾아 더하기만(CPU) (`lut-based-lowbit-gemv`)

- 분류: `simd-intrinsics`
- 병목: `compute-bound`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [Vahe1994/AQLM](../../analyses/Vahe1994__AQLM.md)

- 근거: [inference_lib/src/aqlm/inference_kernels/numba_kernel.py · numba_gemm_lut](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/inference_lib/src/aqlm/inference_kernels/numba_kernel.py)
- 학습에 쓰는 법: CPU 롤아웃 워커에서 저비트 정책을 돌릴 때 곱셈을 표 조회 + 덧셈으로 바꾼다
- 함정: 코드북이 작을 때(2^8)만 표 계산 비용이 이득, 출력 차원이 클수록 유리

```
@numba.njit(parallel=True)
def numba_gemv_lut_(x, codebooks, codes_alt, scales):
    lut = x.reshape(-1, in_group_size) @ codebooks.reshape(-1, in_group_size).T
    for j in numba.prange(num_input_groups):
        ... output_vec[i] += lut[j, c, codes_alt[j, i, c]]
```

