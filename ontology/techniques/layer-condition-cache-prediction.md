# 스텐실의 재사용 거리와 캐시 크기로 어느 레벨에서 적중/미스할지 해석적으로 예측(레이어 조건) (`layer-condition-cache-prediction`)

- 분류: `cache-blocking`
- 병목: `cache-miss`, `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [RRZE-HPC/kerncraft](../../analyses/RRZE-HPC__kerncraft.md)

- 근거: [kerncraft/cacheprediction.py · LayerConditionPredictor, CacheSimulationPredictor](https://github.com/RRZE-HPC/kerncraft/blob/66433e629256bb3d0550a630de77ff23e2257006/kerncraft/cacheprediction.py)
- 학습에 쓰는 법: 격자 기반 시뮬(유체·지형)에서 블록 크기를 레이어 조건이 L2 안에 맞도록 고른다
- 함정: 모든 루프 보폭이 1이고 배열 참조가 선형일 때만 적용, 아니면 캐시 시뮬레이터 사용

