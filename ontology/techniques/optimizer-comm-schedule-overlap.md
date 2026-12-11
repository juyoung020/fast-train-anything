# 옵티마이저 step 안에서 뱅크별 reduce_scatter → 갱신 → all_gather 순서를 명시적으로 짜고 희소 행 교환을 그 사이에 끼워 통신 겹침 (`optimizer-comm-schedule-overlap`)

- 분류: `communication-overlap`
- 병목: `communication`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [KellerJordan/modded-nanogpt](../../analyses/KellerJordan__modded-nanogpt.md)

- 근거: [track_1_short/optim/anvil.py · SparseUpdate (launch/update/finish), scatter_order, work_order](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/optim/anvil.py), [track_1_short/perf/deferred_gathers.py · deferred gathers](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/perf/deferred_gathers.py)
- 학습에 쓰는 법: 분산 Muon/샤드 옵티마이저는 통신 순서를 직접 정해 계산 뒤에 숨긴다.

