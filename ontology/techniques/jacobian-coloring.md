# 거리-2 그래프 색칠로 희소 야코비안을 색 수만큼의 섭동으로 계산 (`jacobian-coloring`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [mdolab/dafoam](../../analyses/mdolab__dafoam.md)

- 근거: [src/adjoint/DAColoring/DAColoring.C · parallelD2Coloring](https://github.com/mdolab/dafoam/blob/0f9cd395cf822b5b2f03de26f21fbb488d1aea18/src/adjoint/DAColoring/DAColoring.C)
- 학습에 쓰는 법: 희소 야코비안이 필요한 시스템 식별·MPC 선형화는 색칠로 열 묶음을 한 번에 섭동/JVP 한다.
- 함정: 색이 10000 개를 넘으면 오류로 간주(코드 주석)

