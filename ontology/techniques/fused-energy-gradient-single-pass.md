# 제곱거리로 에너지와 기울기를 한 번에(sqrt 제거) (`fused-energy-gradient-single-pass`)

- 분류: `differentiation`
- 병목: `algorithmic-complexity`, `memory-roundtrip`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [the-dual-space/pysampling](../../analyses/the-dual-space__pysampling.md)

- 근거: [src/pysampling/algorithms/riesz.py · riesz_energy_and_grad](https://github.com/the-dual-space/pysampling/blob/e509d965bc01fdca76443475c8c714e09ee55817/src/pysampling/algorithms/riesz.py)
- 학습에 쓰는 법: 손으로 미분 가능한 목적은 목적값과 기울기를 공유 중간값(제곱거리)으로 한 번에 계산해 두 번 순회를 없앤다.
- 함정: 대각선을 inf 로 두면 음수 거듭제곱이 0 이 되어 자기쌍 마스크 분기가 없어짐 — 0 으로 두면 inf 폭발

```
d2 = np.einsum("ijk,ijk->ij", diff, diff)  # (n, n) squared distances
np.fill_diagonal(d2, np.inf)
w = d2 ** (-s / 2.0 - 1.0)  # D2^(-s/2-1); diagonal -> 0
energy = 0.5 * np.sum(d2 ** (-s / 2.0))
grad = -s * np.einsum("ijk,ij->ik", diff, w)
```

