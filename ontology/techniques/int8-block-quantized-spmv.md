# 블록 행렬 행마다 스케일(uint8)+int8 값으로 양자화해 SpMV 대역폭 절감, CPU와 같은 인코딩 함수 공유 (`int8-block-quantized-spmv`)

- 분류: `quantization`
- 병목: `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [su2code/SU2](../../analyses/su2code__SU2.md)

- 근거: [Common/src/linear_algebra/CSysMatrixGPU.cu · QuantizeDiagonalBlocksKernel / QuantizedBlockLDU_SpMV_kernel (EncodeQuantRow)](https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/Common/src/linear_algebra/CSysMatrixGPU.cu)
- 학습에 쓰는 법: 근사로 충분한 전처리기·대리 연산자는 int8+행 스케일로 저장해 메모리 대역폭 병목을 줄인다
- 함정: 양자화 행렬은 전처리·근사 연산자 용도(정확도 손실) — 추정

```
partial += static_cast<int8_t>(packed) * xk[jVar];
partial += static_cast<int8_t>(packed >> 8) * xk[jVar + 1];
```

