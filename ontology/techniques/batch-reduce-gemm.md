# BRGeMM — 주소 배열로 주어진 여러 작은 A_i·B_i 곱을 한 커널 안에서 같은 C 누산기에 합산(C += Σ A_i B_i), 합성곱·RNN·어텐션을 이 하나로 표현 (`batch-reduce-gemm`)

- 분류: `kernel-structure`
- 병목: `launch-overhead`, `memory-roundtrip`
- 사용 저장소: 2개

다른 이름: BRGEMM TPP — 여러 A_i·B_i 곱을 하나의 C 누산기로(주소/오프셋/스트라이드 3종 배치) / BRGeMM — 주소 배열로 주어진 여러 작은 A_i·B_i 곱을 한 커널 안에서 같은 C 누산기에 합산(C += Σ A_i B_i), 합성곱·RNN·어텐션을 이 하나로 표현

## 사례

### [libxsmm/libxsmm](../../analyses/libxsmm__libxsmm.md)

- 근거: [documentation/libxsmm_mm.md · batch-reduce](https://github.com/libxsmm/libxsmm/blob/55c1e2da67b047420091eadf7b56898a861933ef/documentation/libxsmm_mm.md)
- 학습에 쓰는 법: 합성곱·어텐션 블록을 TPP 로 구성(LIBXSMM-DNN, TPP PyTorch 확장)

### [uxlfoundation/oneDNN](../../analyses/uxlfoundation__oneDNN.md)

- 근거: [doc/ukernel_api/operations/brgemm.md · Batch-Reduce General Matrix Multiplication](https://github.com/uxlfoundation/oneDNN/blob/524046ff905374b6403985c0b0d868b08f07587d/doc/ukernel_api/operations/brgemm.md), [src/cpu/x64/brgemm/brgemm.cpp · brgemm_kernel_execute](https://github.com/uxlfoundation/oneDNN/blob/524046ff905374b6403985c0b0d868b08f07587d/src/cpu/x64/brgemm/brgemm.cpp)
- 학습에 쓰는 법: 그래디언트 누적·합성곱처럼 '여러 곱의 합' 은 중간 C 를 메모리에 쓰지 않고 레지스터에서 합산

```
The batch-reduce General Matrix Multiplication ukernel (BRGeMM) is an operation
that computes a small matrix multiplication batch and accumulates their results
```

