# sharkdp/hyperfine

## 개요
명령줄 벤치(Rust). 프로세스 단위 측정의 잡음원을 체계적으로 다룬다.

## 기법
- `harness-overhead-calibration`: 빈 명령 50회로 셸 시간 평균 → 차감.
- `randomized-env-offset`: `"X".repeat(rand(0..4096))` 환경변수 — Mytkowicz 2009 배치 편향 대응.
- `robust-outlier-warning`: 수정 Z > 1.4826×10, 첫 실행 이상치 경고.
- `prepare-conclude-outside-timing`: --prepare/--conclude 측정 밖, 반복 수 계산(`min_benchmarking_time / (측정+오버헤드+준비+정리)`)에는 포함.

## 학습에 쓰는 법
학습 스크립트 전체 비교 시 `hyperfine -w 1 --prepare 'drop caches' 'python train.py --steps 200'`. 1초 미만 차이는 프로세스 안 측정으로.

## 출처
- https://github.com/sharkdp/hyperfine/blob/c5161524980522320c7d3425e714cc0965a869a5/src/benchmark/executor.rs
- https://github.com/sharkdp/hyperfine/blob/c5161524980522320c7d3425e714cc0965a869a5/src/util/randomized_environment_offset.rs
- https://github.com/sharkdp/hyperfine/blob/c5161524980522320c7d3425e714cc0965a869a5/src/outlier_detection.rs
- https://github.com/sharkdp/hyperfine/blob/c5161524980522320c7d3425e714cc0965a869a5/src/benchmark/mod.rs
