# 스케줄 결정을 하나씩 내리는 거친→고운 빔 탐색, 각 부분 상태를 작은 신경망 비용 모델(특징 = 루프 중첩 통계)로 평가, 무작위 드롭아웃으로 다양화 (`learned-cost-model-beam-search`)

- 분류: `autotuning`
- 병목: `developer-time`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [halide/Halide](../../analyses/halide__Halide.md)

- 근거: [src/autoschedulers/adams2019/AutoSchedule.cpp · optimal_schedule_pass / random_dropout](https://github.com/halide/Halide/blob/5d95a5ab2fbb8187f44f2dc6d1a1a6b1a417d466/src/autoschedulers/adams2019/AutoSchedule.cpp), [src/autoschedulers/adams2019/DefaultCostModel.cpp · DefaultCostModel](https://github.com/halide/Halide/blob/5d95a5ab2fbb8187f44f2dc6d1a1a6b1a417d466/src/autoschedulers/adams2019/DefaultCostModel.cpp), [src/autoschedulers/adams2019/retrain_cost_model.cpp · main](https://github.com/halide/Halide/blob/5d95a5ab2fbb8187f44f2dc6d1a1a6b1a417d466/src/autoschedulers/adams2019/retrain_cost_model.cpp)
- 학습에 쓰는 법: 측정 없이 예측만으로 스케줄 후보를 걸러야 할 때(컴파일 시간 제한) 쓰는 틀
- 함정: 비용 모델은 대상 장비 측정으로 재학습(retrain_cost_model) 해야 정확

```
// A single pass of coarse-to-fine beam search.
int progress = s->num_decisions_made * params.beam_size + expanded;
internal_error << "Ran out of legal states with beam size " << params.beam_size << "\n";
```

