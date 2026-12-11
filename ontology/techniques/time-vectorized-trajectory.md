# 시간축 전 노드를 한 벡터로 동시 계산(시간 루프 대신 num_nodes 배열 + 적분 행렬) (`time-vectorized-trajectory`)

- 분류: `vectorization`
- 병목: `algorithmic-complexity`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [mdolab/openconcept](../../analyses/mdolab__openconcept.md)

- 근거: [openconcept/mission/phases.py · Integrator(num_nodes=nn, method="simpson")](https://github.com/mdolab/openconcept/blob/6351bf43591c7e680418d349eafbaca747baaee1/openconcept/mission/phases.py), [openconcept/utilities/math/integrals.py · simpson_cache_matrix, bdf3_cache_matrix](https://github.com/mdolab/openconcept/blob/6351bf43591c7e680418d349eafbaca747baaee1/openconcept/utilities/math/integrals.py)
- 학습에 쓰는 법: 궤적 최적화·시스템 식별에서 시간 루프를 행렬곱 하나로 바꿔 배치·미분을 한 번에
- 함정: 상태가 적분 결과에 의존하므로 전체를 Newton으로 동시에 풀어야 함(암묵 결합)
- 함정: Simpson은 노드 수 홀수 필요

```
jacmat_data = np.tile(np.array([5, 8, -1, -1, 8, 5]) / 12, (n - 1) // 2)
ia = sp.linalg.inv(a)
c = ia.dot(b)   # 누적 적분 = 상수 희소 행렬 tri_mat @ dqdt
```

