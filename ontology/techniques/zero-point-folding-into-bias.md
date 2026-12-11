# 입력 영점 기여(lhs_offset x 가중치 행 합)를 바이어스에 미리 접어 내부 루프에서 영점 덧셈 제거 (`zero-point-folding-into-bias`)

- 분류: `quantization`
- 병목: `instruction-throughput`
- 사용 저장소: 3개

다른 이름: 가중치 영점(-8)을 활성 블록 합(d*sum, q8_1 의 ds.y)과 한 번 곱해 보정 / 영점을 scale*zero 로 미리 곱한 scaled_zeros 로 저장해 역양자화를 w*s - sz 한 번의 FMA 로 / 입력 영점 기여(lhs_offset x 가중치 행 합)를 바이어스에 미리 접어 내부 루프에서 영점 덧셈 제거

## 사례

### [ARM-software/CMSIS-NN](../../analyses/ARM-software__CMSIS-NN.md)

- 근거: [Source/NNSupportFunctions/arm_nn_mat_mult_nt_t_s8.c · arm_nn_mat_mult_nt_t_s8 (ARM_MATH_DSP)](https://github.com/ARM-software/CMSIS-NN/blob/f71cc0028b81cfc68e9251368e0fc35d62cf15ff/Source/NNSupportFunctions/arm_nn_mat_mult_nt_t_s8.c)
- 학습에 쓰는 법: int8 정책 추론에서 (x - zx)·W 를 x·W - zx·sum(W) 로 분해해 합을 미리 계산
- 함정: 행 합은 가중치가 상수면 오프라인으로 미리 계산 가능(여기선 호출마다 계산)

```
for (int32_t x = 0; x < rhs_cols; ++x) {
    lhs_offset_contribution0 += rhs[x];
    lhs_offset_contribution1 += rhs[x + rhs_cols];
}
lhs_offset_contribution0 *= lhs_offset;
if (bias) lhs_offset_contribution0 += bias[rhs_rows_idx];
int32_t res00 = lhs_offset_contribution0;   // 누산기 초기값으로 사용
```

### [ggml-org/llama.cpp](../../analyses/ggml-org__llama.cpp.md)

- 근거: [ggml/src/ggml-cuda/quantize.cu · quantize_q8_1 (y[ib].ds = make_half2(d, d * sum))](https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/ggml/src/ggml-cuda/quantize.cu), [ggml/src/ggml-cuda/vecdotq.cuh · vec_dot_q4_0_q8_1_impl](https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/ggml/src/ggml-cuda/vecdotq.cuh)
- 학습에 쓰는 법: 비대칭 양자화 GEMM 은 영점×활성합을 활성 양자화 때 같이 구해 내부 루프에서 영점 빼기를 없앤다

```
const int sum = warp_reduce_sum<QK8_1, true>((int) q);
y[ib].ds = make_half2(d, d * sum);
```

### [mit-han-lab/llm-awq](../../analyses/mit-han-lab__llm-awq.md)

- 근거: [awq/kernels/csrc/quantization_new/gemv/gemv_cuda.cu · gemv_kernel (local_scaled_zeros)](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/kernels/csrc/quantization_new/gemv/gemv_cuda.cu)
- 학습에 쓰는 법: 역양자화식을 FMA 하나로 만들 수 있게 상수를 미리 접는다

