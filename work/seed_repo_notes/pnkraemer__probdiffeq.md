# pnkraemer/probdiffeq

- 분야: 확률적(필터링 기반) ODE 솔버 / JAX

## 속도 주장
- 처리량 수치 없음. 목적은 불확실성 추정
- work-precision 그래프 벤치마크 (`benchmarks/A0~A5`, `B0`)

## 기법
- 상태공간 분해 isotropic / blockdiag / matfree로 고차원 처리 (`probdiffeq/_probdiffeq/ssm_impl_*.py`)

## 의미
- 속도 기법 원천으로서 가치는 낮음. work-precision(같은 정확도에서 비용) 비교 방식만 참고
