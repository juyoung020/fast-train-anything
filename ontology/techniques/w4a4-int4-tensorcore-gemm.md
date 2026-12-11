# 활성을 실행 중 토큰별 대칭 INT4 로 양자화·니블 패킹 후 CUTLASS int4b_t 텐서코어 GEMM(INT32 누적) + 행·열 스케일 역양자화 (`w4a4-int4-tensorcore-gemm`)

- 분류: `tensor-cores`
- 병목: `compute-bound`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [spcl/QuaRot](../../analyses/spcl__QuaRot.md)

- 근거: [quarot/kernels/gemm.cu · matmul_host](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/kernels/gemm.cu), [quarot/kernels/quant.cu · sym_quantize_f16_i4_kernel / sym_dequantize_i32_f16_kernel](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/kernels/quant.cu), [quarot/nn/linear.py · Linear4bit.forward](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/nn/linear.py)
- 학습에 쓰는 법: Ampere/Ada 에서 큰 배치 추론(롤아웃 대량 평가)의 GEMM 을 4비트 정수 텐서코어로
- 함정: 양자화·GEMM·역양자화가 별도 커널이라 작은 배치에선 발사·메모리 왕복이 이득을 갉아먹음(추정)
- 함정: INT4 텐서코어는 Hopper 에서 제거됨 — sm80/sm89 전용 경로

```
using Gemm = cutlass::gemm::device::Gemm<cutlass::int4b_t, RowMajor, cutlass::int4b_t, ColumnMajor,
    int32_t, RowMajor, int32_t, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80>;
x = quarot.matmul(x, self.weight)
return quarot.sym_dequant(x, scales_x, self.weight_scales)
```

