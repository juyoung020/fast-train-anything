# 비동기 섬 모델 — 섬마다 독립 진화, 토폴로지 따라 이주(병렬성과 다양성을 동시에) (`island-model-parallel-evolution`)

- 분류: `gradient-free`
- 병목: `load-imbalance`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [esa/pygmo2](../../analyses/esa__pygmo2.md)

- 근거: [pygmo/_py_islands.py · mp_island.run_evolve / ipyparallel_island](https://github.com/esa/pygmo2/blob/dd86770687ced2f53278516909532ae5755bfec6/pygmo/_py_islands.py), [pygmo/expose_topologies.cpp · topology bindings](https://github.com/esa/pygmo2/blob/dd86770687ced2f53278516909532ae5755bfec6/pygmo/expose_topologies.cpp)
- 학습에 쓰는 법: HPO·진화 전략·PBT 를 섬 단위로 병렬화하고 섬 사이 우수 개체(하이퍼파라미터·정책 가중치)를 주기적으로 이주.
- 함정: use_pool=False 는 진화마다 새 프로세스를 spawn(느리지만 이주 연구에 필요할 때).

