# 필요한 개수만큼 순위가 매겨지면 정렬 중단(n_stop_if_ranked, n_fronts) (`early-stop-partial-sort`)

- 분류: `divergence`
- 병목: `algorithmic-complexity`
- 사용 저장소: 2개

다른 이름: 상위 ncandidates 만 partial_sort / 필요한 개수만큼 순위가 매겨지면 정렬 중단(n_stop_if_ranked, n_fronts)

## 사례

### [google-deepmind/mujoco_mpc](../../analyses/google-deepmind__mujoco_mpc.md)

- 근거: [mjpc/planners/sampling/planner.cc · OptimizePolicyCandidates](https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/mjpc/planners/sampling/planner.cc)
- 학습에 쓰는 법: CEM/엘리트 선택은 전체 정렬 대신 부분 정렬.

```
std::partial_sort(trajectory_order.begin(), trajectory_order.begin() + ncandidates, trajectory_order.end(), ...)
```

### [the-dual-space/pymoo](../../analyses/the-dual-space__pymoo.md)

- 근거: [pymoo/util/nds/non_dominated_sorting.py · NonDominatedSorting.do](https://github.com/the-dual-space/pymoo/blob/e0c04bd5ba420111d31662e624f2f43c53f10425/pymoo/util/nds/non_dominated_sorting.py)
- 학습에 쓰는 법: 생존 선택처럼 상위 k 개만 필요하면 전체 정렬 대신 부분 정렬로 멈춘다.

```
if n_stop_if_ranked is not None and n_ranked >= n_stop_if_ranked:
    break
```

