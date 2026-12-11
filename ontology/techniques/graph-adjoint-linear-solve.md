# 전역 K U = F를 그래프의 solve_linear 노드로 두고 역모드(adjoint)로 설계변수 기울기 (`graph-adjoint-linear-solve`)

- 분류: `differentiation`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [LSDOlab/aframe](../../analyses/LSDOlab__aframe.md)

- 근거: [aframe/core/frame.py · Frame.solve](https://github.com/LSDOlab/aframe/blob/630e63e317e5bdc5bb2cc9245f9df68478fe161f/aframe/core/frame.py), [tests/test_gradients.py · test_gradients_match_finite_differences](https://github.com/LSDOlab/aframe/blob/630e63e317e5bdc5bb2cc9245f9df68478fe161f/tests/test_gradients.py)
- 학습에 쓰는 법: 구조/시뮬 내부 선형 풀이를 미분 가능한 노드로 두어 설계변수 수와 무관한 비용으로 기울기.
- 함정: 전역 K가 밀집(dim×dim) — 노드 수가 커지면 메모리·풀이 비용 O(n^3)(추정)

```
self.U = U = csdl.solve_linear(self.K, self.F)
```

