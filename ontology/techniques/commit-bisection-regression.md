# 야간 A/B에서 지표 변화가 7%를 넘으면 두 커밋 사이를 이분 탐색해 성능 회귀 커밋 특정 (`commit-bisection-regression`)

- 분류: `verification`
- 병목: `correctness-risk`, `developer-time`
- 사용 저장소: 1개

## 사례

### [pytorch/benchmark](../../analyses/pytorch__benchmark.md)

- 근거: [bisection.py · TorchBenchBisection.run, BisectionTargetRepo.get_mid_commit](https://github.com/pytorch/benchmark/blob/1b11265ba1eda66ac90330649a48c569693eee07/bisection.py), [userbenchmark/torch-nightly/regression_detector.py · DEFAULT_REGRESSION_DELTA_THRESHOLD](https://github.com/pytorch/benchmark/blob/1b11265ba1eda66ac90330649a48c569693eee07/userbenchmark/torch-nightly/regression_detector.py)
- 학습에 쓰는 법: 학습 처리량이 떨어졌을 때 마지막 정상 커밋과 사이를 자동 이분 탐색
- 함정: 의존 저장소(torchvision 등)를 같은 날짜로 맞춰 체크아웃해야 함(_checkout_non_target_repos)

```
DEFAULT_REGRESSION_DELTA_THRESHOLD = 0.07
delta = (treatment_metric - control_metric) / control_metric
if abs(delta) > DEFAULT_REGRESSION_DELTA_THRESHOLD: details[...] = ...
```

