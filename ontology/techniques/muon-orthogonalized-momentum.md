# 2D 가중치의 모멘텀을 Newton-Schulz/Polar Express 다항식 반복으로 직교화해 갱신(Muon→ANVIL), 같은 모양 행렬은 뱅크로 묶어 배치 처리 (`muon-orthogonalized-momentum`)

- 분류: `optimizer-design`
- 병목: `iteration-count`, `sample-efficiency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [KellerJordan/modded-nanogpt](../../analyses/KellerJordan__modded-nanogpt.md)

- 근거: [track_1_short/optim/anvil.py · ANVIL_MAPS / anvil_cascade / AnvilAndAdam](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/optim/anvil.py)
- 효과: claim: Muon 도입 등으로 45분 → 40초 경로의 핵심(토큰 10B → 330M); source: README.md; conditions: 다른 기법과 합산 효과
- 학습에 쓰는 법: RL 정책·가치망의 은닉 행렬에도 적용 가능한 표본 효율형 옵티마이저. 같은 shape끼리 bmm 배치.
- 함정: 임베딩·lm_head·스칼라는 Adam으로 따로(행렬 파라미터만 직교화).
- 함정: 계수는 실행마다 재도출한 값 — 다른 모델 크기엔 그대로 옮기기 어렵다.

```
# Six quintic spectral maps applied to the velocity Gram, re-derived for this run
ANVIL_MAPS = [
    (3.923798038567, -6.095026865488, 3.905234618423),
    (3.278126713798, -3.328923386476, 0.989127286973), ... ]
```

