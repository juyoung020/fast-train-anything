# 터보 끄기·SMT 끄기·isolcpus·C-state·GPU 응용 클록 고정을 점검/설정하고 스로틀 사유를 기록 (`machine-noise-control`)

- 분류: `measurement`
- 병목: `measurement-error`
- 사용 저장소: 1개

## 사례

### [pytorch/benchmark](../../analyses/pytorch__benchmark.md)

- 근거: [torchbenchmark/util/machine_config.py · set_intel_no_turbo_state, set_hyper_threading, get_isolated_cpus, set_nvidia_graphics_clock, get_nvidia_throttle_reasons](https://github.com/pytorch/benchmark/blob/1b11265ba1eda66ac90330649a48c569693eee07/torchbenchmark/util/machine_config.py)
- 학습에 쓰는 법: 학습 속도 기록에 스로틀 사유를 함께 남겨 열·전력 제한 구간을 걸러낸다
- 함정: 클록을 낮게 고정(예 900 MHz)하면 절대 성능은 떨어지지만 재현성이 오름 — 상대 비교용

```
queries = ["gpu_idle", "applications_clocks_setting", "sw_power_cap", "hw_slowdown",
           "hw_thermal_slowdown", "hw_power_brake_slowdown", "sw_thermal_slowdown", "sync_boost"]
query_str = ",".join(["clocks_throttle_reasons." + q for q in queries])
```

