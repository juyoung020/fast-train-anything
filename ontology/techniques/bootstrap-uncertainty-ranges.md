# 부트스트랩으로 고유값·부분공간 거리 신뢰 구간 (`bootstrap-uncertainty-ranges`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [mathLab/ATHENA](../../analyses/mathLab__ATHENA.md)

- 근거: [athena/subspaces.py · Subspaces._compute_bootstrap_ranges](https://github.com/mathLab/ATHENA/blob/bfd14a1bdad66bfac8b34164ee5603bdbf74bdad/athena/subspaces.py)
- 학습에 쓰는 법: 표본 수가 충분한지 차원 축소 결과의 흔들림으로 판단한다.
- 함정: n_boot(기본 100) 배 비용

