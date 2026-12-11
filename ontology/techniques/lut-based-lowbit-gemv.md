# 활성 4개(g=4) 의 ±b 조합 합 16개를 표로 만들고(대칭으로 절반만 계산, lut[g] = -lut[15-g]), 가중치 니블을 인덱스로 vqtbl1q_u8 조회해 누적 — 역양자화·곱셈 제거 (`lut-based-lowbit-gemv`)

- 분류: `simd-intrinsics`
- 병목: `compute-bound`, `instruction-throughput`, `memory-bandwidth`
- 사용 저장소: 3개

다른 이름: TL1/TL2 — 활성 2~3개 묶음의 가능한 모든 부분합을 INT8 표로 만들고(lut_ctor), 가중치 니블을 인덱스로 vqtbl1q_s8 / pshufb 조회해 곱셈 없이 누적 / 입력 묶음 x 모든 코드북 항목 내적을 먼저 표(LUT)로 계산하고 출력은 코드로 표를 찾아 더하기만(CPU) / 활성 4개(g=4) 의 ±b 조합 합 16개를 표로 만들고(대칭으로 절반만 계산, lut[g] = -lut[15-g]), 가중치 니블을 인덱스로 vqtbl1q_u8 조회해 누적 — 역양자화·곱셈 제거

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

### [microsoft/BitNet](../../analyses/microsoft__BitNet.md)

- 근거: [preset_kernels/bitnet_b1_58-3B/bitnet-lut-kernels-tl1.h · lut_ctor / tbl_impl_3200_8640](https://github.com/microsoft/BitNet/blob/0b341e582afbf9e1011f24744b554c96a3477eb5/preset_kernels/bitnet_b1_58-3B/bitnet-lut-kernels-tl1.h)
- 학습에 쓰는 법: 극저비트 가중치 x 작은 활성 묶음 구조면 곱셈을 레지스터 표 조회(16바이트 vqtbl)로 대체
- 함정: 표 값은 활성 per-tensor 스케일(127/max)로 INT8 양자화 — 표 자체가 근사
- 함정: 모델 모양(M,K)마다 BM·BK 상수를 박은 커널을 코드 생성(utils/codegen_tl1.py)해야 함

```
uint8x16_t vec_a0_top = vshrq_n_u8(vec_a_0, 4);
uint8x16_t vec_a0_bot = vandq_u8(vec_a_0, vec_mask);
int8x16_t  vec_v_0_left_tmp0 = vqtbl1q_s8(vec_lut[8 * k + 0], vec_a0_top);
int8x16x2_t vec_v_left_0 = vzipq_s8(vec_v_0_left_tmp1, vec_v_0_left_tmp0);
vec_c[0] += vec_v_left_0.val[0];
```

### [microsoft/T-MAC](../../analyses/microsoft__T-MAC.md)

- 근거: [python/t_mac/intrins/lut_ctor.cc · lut_ctor_g4_int8_impl](https://github.com/microsoft/T-MAC/blob/b7dd3dc51e69f7ebf25d6c1176f8824b2266eced/python/t_mac/intrins/lut_ctor.cc), [python/t_mac/intrins/tbl.cc · tbl (vqtbl1q_u8)](https://github.com/microsoft/T-MAC/blob/b7dd3dc51e69f7ebf25d6c1176f8824b2266eced/python/t_mac/intrins/tbl.cc)
- 효과: claim: llama.cpp 대비 4~5배(3B BitNet 토큰 생성); source: README.md; conditions: Surface Laptop 7, 1~4코어
- 학습에 쓰는 법: 1~2비트 양자화 정책을 엣지 CPU 에서 돌릴 때 곱셈 없는 표 조회 GEMV
- 함정: 표는 int8 로 양자화(스케일·바이어스 별도) — 표 양자화 오차
- 함정: 비트 수가 늘면 비트 평면별 조회·시프트 합이 늘어 이득 감소(4비트보다 1~2비트에서 유리)

```
vec_lut[g] = vec_bs.val[0];
... vec_lut[g] = vec_lut[g] + vec_bs.val[1];  (또는 -)
vec_lut[g] = -vec_lut[15 - g];              // 대칭 절반
uint8x16_t vec_v_bot_low = vqtbl1q_u8(vec_lut[k].val[0], vec_a_bot);
uint8x16_t vec_v_bot_high = vqtbl1q_u8(vec_lut[k].val[1], vec_a_bot);
```

