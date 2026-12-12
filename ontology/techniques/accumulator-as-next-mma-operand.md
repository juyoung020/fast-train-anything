# 16x8 MMA 의 fp32 누산 조각을 레지스터 안에서 half 로 변환·재배치해 다음 16x16 MMA 의 A 피연산자로 바로 사용(공유메모리 왕복 없음 (`accumulator-as-next-mma-operand`)

- 분류: `tensor-cores`
- 병목: `memory-roundtrip`, `register-pressure`
- 사용 저장소: 1개

다른 이름: 16x8 MMA 의 fp32 누산 조각을 레지스터 안에서 half 로 변환·재배치해 다음 16x16 MMA 의 A 피연산자로 바로 사용(공유메모리 왕복 없음, 연속 GEMM)

## 사례

### [modular/modular](../../analyses/modular__modular.md)

- 근거: [max/kernels/src/linalg/matmul/gpu/_multistage_gemm_gpu.mojo · _pack_c_frags_as_a_frags](https://github.com/modular/modular/blob/f15175c6a84bc36b2b1946131084757be87c7980/max/kernels/src/linalg/matmul/gpu/_multistage_gemm_gpu.mojo)
- 학습에 쓰는 법: 2층 MLP(Linear→활성화→Linear)를 한 커널로 짤 때 첫 GEMM 결과를 레지스터에서 두 번째 GEMM 입력으로
- 함정: fp32→half 다운캐스트로 정밀도 손실 — attention P·V 처럼 범위가 정규화된 경우에 적합

```
"""Packs the `(2 * num_m_mmas, c_frag_size)` fp32 output fragments of a
16x8 mma into the `(num_m_mmas, 2 * c_frag_size)` half-precision A
fragments of a 16x16 mma, so an accumulator tile feeds the next mma as
its A operand."""
```

