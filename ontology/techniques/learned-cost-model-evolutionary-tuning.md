# 스케줄 후보를 진화 탐색(돌연변이)으로 만들고 XGBoost 비용 모델로 순위를 매겨 상위+ε-탐욕 무작위만 실측, 측정값으로 모델 재학습 (`learned-cost-model-evolutionary-tuning`)

- 분류: `autotuning`
- 병목: `developer-time`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [apache/tvm](../../analyses/apache__tvm.md)

- 근거: [src/s_tir/meta_schedule/search_strategy/evolutionary_search.cc · EvolutionarySearch (population_size, genetic_num_iters, genetic_mutate_prob, eps_greedy, init_measured_ratio)](https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/src/s_tir/meta_schedule/search_strategy/evolutionary_search.cc), [python/tvm/s_tir/meta_schedule/cost_model/xgb_model.py · XGBModel (num_warmup_samples=100, average_peak_score)](https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/python/tvm/s_tir/meta_schedule/cost_model/xgb_model.py)
- 학습에 쓰는 법: 측정 비용이 큰 커널·하이퍼파라미터 탐색에서 대리 모델로 후보를 걸러 실측 횟수를 줄이는 틀
- 함정: 측정 샘플이 num_warmup_samples(100) 미만이면 모델 예측을 쓰지 않음 — 초반엔 사실상 무작위
- 함정: num_empty_iters_before_early_stop 으로 새 후보가 안 나오면 조기 종료

```
inline std::vector<Schedule> SampleInitPopulation(int num);
inline std::vector<Schedule> PickWithEpsGreedy(const std::vector<Schedule>& inits, ...
masses.push_back(1.0 - genetic_mutate_prob);
```

