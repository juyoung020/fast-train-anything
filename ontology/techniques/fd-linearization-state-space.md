# 트림점에서 전진 차분(epsilon 0.01) 야코비안으로 선형 A/B/C/D 행렬 생성 (`fd-linearization-state-space`)

- 분류: `differentiation`
- 병목: `developer-time`
- 사용 저장소: 1개

## 사례

### [DLR-AE/LoadsKernel](../../analyses/DLR-AE__LoadsKernel.md)

- 근거: [loadskernel/solution_sequences.py · SolutionSequences.approx_jacobian](https://github.com/DLR-AE/LoadsKernel/blob/f7d90f147bce2492683b00fdadc3c007f15f09bd/loadskernel/solution_sequences.py)
- 학습에 쓰는 법: 비선형 비행 모델을 선형화해 LQR·안정성 분석이나 빠른 선형 대리 모델로 쓴다.

