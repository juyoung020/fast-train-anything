# 지평선 노드별 동역학·비용·미분 계산을 스레드 병렬(parallelFor), 비용 합은 omp simd reduction (`per-node-parallel-derivatives`)

- 분류: `cpu-parallel`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [loco-3d/crocoddyl](../../analyses/loco-3d__crocoddyl.md)

- 근거: [include/crocoddyl/core/optctrl/shooting.hxx · ShootingProblemTpl::calc / calcDiff](https://github.com/loco-3d/crocoddyl/blob/4d12efc344344d2bcfc8a9ffdd67df4b1afea70d/include/crocoddyl/core/optctrl/shooting.hxx)
- 학습에 쓰는 법: 추정: GPU로 옮기면 (노드 × 환경) 2차원 그리드. 지평선 전체 미분이 독립이라 RL 환경 배치와 같은 축으로 펼칠 수 있다.
- 함정: 노드마다 data 객체를 따로 둬야(running_datas_[i]) 경쟁이 없다.
- 함정: MULTITHREADING 없이 빌드되면 set_nthreads 는 경고만 내고 무시.

```
parallelFor(0, T_, nthreads_, [&](const std::size_t i) {
  running_models_[i]->calcDiff(running_datas_[i], xs[i], us[i]);
});
terminal_model_->calcDiff(terminal_data_, xs.back());
#pragma omp simd reduction(+ : cost_)
for (std::size_t i = 0; i < T_; ++i) cost_ += running_datas_[i]->cost;
```

