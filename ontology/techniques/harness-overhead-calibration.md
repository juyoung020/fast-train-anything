# 빈 명령을 50회 실행해 셸 생성 시간을 재고 모든 측정에서 뺌 (`harness-overhead-calibration`)

- 분류: `measurement`
- 병목: `measurement-error`
- 사용 저장소: 1개

## 사례

### [sharkdp/hyperfine](../../analyses/sharkdp__hyperfine.md)

- 근거: [src/benchmark/executor.rs · ShellExecutor::calibrate, shell_spawning_time](https://github.com/sharkdp/hyperfine/blob/c5161524980522320c7d3425e714cc0965a869a5/src/benchmark/executor.rs)
- 학습에 쓰는 법: 학습 스크립트 단위 비교에서 파이썬 시작·임포트 시간을 따로 재서 빼거나, 프로세스 안 측정으로 전환
- 함정: 5ms보다 짧은 명령은 보정 오차가 커서 경고(FastExecutionTime) — 이 경우 -N(셸 없이) 사용

```
const COUNT: u64 = 50;
for _ in 0..COUNT { let measurement = self.run_command_and_measure(&Command::new(None, ""), ...); }
self.shell_spawning_time = Some(Measurement { time_wall_clock: measurements.time_wall_clock_mean(), ... })
```

