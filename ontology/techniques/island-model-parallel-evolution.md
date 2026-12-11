# 비동기 섬 모델 — 섬마다 독립 진화, 토폴로지 따라 이주(병렬성과 다양성을 동시에) (`island-model-parallel-evolution`)

- 분류: `gradient-free`
- 병목: `communication`, `load-imbalance`, `wallclock-eval-cost`
- 사용 저장소: 2개

다른 이름: 다중 개체군(섬)을 코어마다 돌리고 상위 개체만 주기적 이주 / 비동기 섬 모델 — 섬마다 독립 진화, 토폴로지 따라 이주(병렬성과 다양성을 동시에)

## 사례

### [astroautomata/PySR](../../analyses/astroautomata__PySR.md)

- 근거: [pysr/sr.py · populations=31, topn=12, fraction_replaced=0.00036, fraction_replaced_hof=0.0614](https://github.com/astroautomata/PySR/blob/a306393b1888d72fefab6c44b8ba3246a7c8fa67/pysr/sr.py), [README.md · Assuming we have 4 cores, this means 2 populations per core, so one is always running.](https://github.com/astroautomata/PySR/blob/a306393b1888d72fefab6c44b8ba3246a7c8fa67/README.md)
- 학습에 쓰는 법: PBT·ES 같은 개체군 학습을 코어당 여러 개체군 + 드문 이주로 구성해 동기화 대기를 숨긴다.
- 함정: 코어당 개체군 2개 이상으로 두어 하나가 이주 대기 중이어도 코어가 놀지 않게 함(README 주석)

### [esa/pygmo2](../../analyses/esa__pygmo2.md)

- 근거: [pygmo/_py_islands.py · mp_island.run_evolve / ipyparallel_island](https://github.com/esa/pygmo2/blob/dd86770687ced2f53278516909532ae5755bfec6/pygmo/_py_islands.py), [pygmo/expose_topologies.cpp · topology bindings](https://github.com/esa/pygmo2/blob/dd86770687ced2f53278516909532ae5755bfec6/pygmo/expose_topologies.cpp)
- 학습에 쓰는 법: HPO·진화 전략·PBT 를 섬 단위로 병렬화하고 섬 사이 우수 개체(하이퍼파라미터·정책 가중치)를 주기적으로 이주.
- 함정: use_pool=False 는 진화마다 새 프로세스를 spawn(느리지만 이주 연구에 필요할 때).

