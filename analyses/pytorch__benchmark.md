# pytorch/benchmark (TorchBench)

## 개요
PyTorch 성능 회귀 감시용 실모델 슈트 + userbenchmark(dynamo·ddp·cpu·optim 등) + 기계 설정 도구 + 회귀 감지·이분 탐색.

## 기법
- `interleaved-ab-measurement`: `speedup_experiment` — eager와 컴파일을 반복마다 번갈아("interleave the runs to handle frequency scaling and load changes"), 중앙값. 프로파일은 별도 실행.
- `machine-noise-control`: `machine_config.py` — intel no_turbo, SMT, isolcpus, max C-state, nvidia-smi 응용 클록 설정, 스로틀 사유 8종 조회.
- `sync-wallclock-latency`: `get_latencies` — 워밍업 후 동기화 사이 time_ns.
- `commit-bisection-regression`: 7% 문턱, `bisection.py` 이분 탐색(의존 저장소 날짜 맞춤).

## 학습에 쓰는 법
최적화 비교는 같은 프로세스 번갈아 실행 + 스로틀 사유 기록 + 회귀 시 이분 탐색.

## 출처
- https://github.com/pytorch/benchmark/blob/1b11265ba1eda66ac90330649a48c569693eee07/userbenchmark/dynamo/dynamobench/common.py
- https://github.com/pytorch/benchmark/blob/1b11265ba1eda66ac90330649a48c569693eee07/torchbenchmark/util/machine_config.py
- https://github.com/pytorch/benchmark/blob/1b11265ba1eda66ac90330649a48c569693eee07/torchbenchmark/util/experiment/metrics.py
- https://github.com/pytorch/benchmark/blob/1b11265ba1eda66ac90330649a48c569693eee07/bisection.py
