# 기울기 공분산 고유분해로 능동 부분공간을 찾아 입력 차원 축소 (`active-subspace-reduction`)

- 분류: `model-reduction`
- 병목: `algorithmic-complexity`, `sample-efficiency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [mathLab/ATHENA](../../analyses/mathLab__ATHENA.md)

- 근거: [athena/subspaces.py · Subspaces._build_decompose_cov_matrix](https://github.com/mathLab/ATHENA/blob/bfd14a1bdad66bfac8b34164ee5603bdbf74bdad/athena/subspaces.py), [athena/active.py · ActiveSubspaces.fit](https://github.com/mathLab/ATHENA/blob/bfd14a1bdad66bfac8b34164ee5603bdbf74bdad/athena/active.py)
- 학습에 쓰는 법: 보상·설계 함수 입력이 수십 차원이면 기울기 표본으로 중요한 몇 방향만 찾고 그 부분공간에서 HPO·대리모델을 돌린다.
- 함정: 기울기가 없으면 'local' 국소 선형 회귀 기울기를 써 정확도가 떨어짐

