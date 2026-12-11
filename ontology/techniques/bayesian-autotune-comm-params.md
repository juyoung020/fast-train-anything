# 퓨전 임계값(0~64MB)·주기(1~100ms)를 처리량(바이트/초) 중앙값 점수로 베이지안 최적화 (`bayesian-autotune-comm-params`)

- 분류: `hyperparameter-optimization`
- 병목: `communication`, `developer-time`
- 사용 저장소: 1개

## 사례

### [horovod/horovod](../../analyses/horovod__horovod.md)

- 근거: [horovod/common/parameter_manager.cc · ParameterManager::Update / Tune](https://github.com/horovod/horovod/blob/369fe98d228e40c374e21a65fb2028e2a78bd0dc/horovod/common/parameter_manager.cc), [horovod/common/optim/bayesian_optimization.cc · BayesianOptimization](https://github.com/horovod/horovod/blob/369fe98d228e40c374e21a65fb2028e2a78bd0dc/horovod/common/optim/bayesian_optimization.cc)
- 학습에 쓰는 법: 버킷 크기 같은 통신 설정은 학습 초반 몇 스텝 처리량을 재서 자동으로 고른다
- 함정: warm-up 표본은 버림(HOROVOD_AUTOTUNE_WARMUP_SAMPLES), 표본당 여러 스텝 평균 후 중앙값으로 잡음 억제

```
{ BayesianVariable::fusion_buffer_threshold_mb, std::pair<double, double>(0, 64) },
{ BayesianVariable::cycle_time_ms, std::pair<double, double>(1, 100) }
scores_[sample_] = total_bytes_ / duration;
std::sort(scores_, scores_ + SAMPLES);
double med_score = scores_[SAMPLES / 2];
```

