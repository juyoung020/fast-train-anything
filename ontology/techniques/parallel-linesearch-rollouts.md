# iLQG 라인서치 스텝(로그 간격) 후보를 병렬 피드백 롤아웃으로 동시에 평가해 최선 선택 (`parallel-linesearch-rollouts`)

- 분류: `gradient-based`
- 병목: `iteration-count`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [google-deepmind/mujoco_mpc](../../analyses/google-deepmind__mujoco_mpc.md)

- 근거: [mjpc/planners/ilqg/planner.cc · iLQGPlanner::NominalTrajectory / FeedbackRollouts / BestRollout](https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/mjpc/planners/ilqg/planner.cc)
- 학습에 쓰는 법: 순차 백트래킹 대신 스텝 후보를 병렬로 평가해 벽시계 시간을 줄인다.
- 함정: 모두 실패하면 이전 궤적 유지·피드백 스케일 0

```
LogScale(linesearch_steps, 1.0, settings.min_linesearch_step, num_trajectory_ - 1);
linesearch_steps[num_trajectory_ - 1] = 0.0;
this->FeedbackRollouts(horizon, pool);
int best_nominal = this->BestRollout();
```

