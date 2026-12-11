# 크기 8단계 모델로 정확도-속도 절충 선택 (`model-size-ladder`)

- 분류: `measurement`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [peterdsharpe/NeuralFoil](../../analyses/peterdsharpe__NeuralFoil.md)

- 근거: [neuralfoil/main.py · model_size ("xxsmall" … "xxxlarge", nn-*.npz)](https://github.com/peterdsharpe/NeuralFoil/blob/987794104fd07fc279971451ce642e9b92b93b08/neuralfoil/main.py), [benchmarking/speed_benchmark.py · model_size 루프, time_function(desired_runtime=1), n_runs=100000](https://github.com/peterdsharpe/NeuralFoil/blob/987794104fd07fc279971451ce642e9b92b93b08/benchmarking/speed_benchmark.py)
- 학습에 쓰는 법: 학습 초기엔 작은 대리모델, 후반엔 큰 모델(다중 충실도 커리큘럼)로 바꿔 쓸 수 있다.

