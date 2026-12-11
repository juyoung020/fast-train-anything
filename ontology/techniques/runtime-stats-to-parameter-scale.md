# QAT 첫 N 스텝은 활성값 통계를 모멘텀 이동평균 버퍼에 모으고 N 스텝 뒤 학습 가능한 스케일 파라미터로 제자리 초기화 (`runtime-stats-to-parameter-scale`)

- 분류: `quantization`
- 병목: `correctness-risk`, `numerical-drift`
- 사용 저장소: 1개

## 사례

### [Xilinx/brevitas](../../analyses/Xilinx__brevitas.md)

- 근거: [src/brevitas/core/scaling/standalone.py · ParameterFromRuntimeStatsScaling.training_forward](https://github.com/Xilinx/brevitas/blob/47d3b31ccdc23d6e0af8c6ddb31efd3abb5b9344/src/brevitas/core/scaling/standalone.py)
- 학습에 쓰는 법: QAT 시작 시 스케일 초기값을 데이터로 잡아 초기 발산을 막는 요령, 학습 스케일(LSQ) 과 함께
- 함정: 카운터가 파이썬 int 속성이라 TorchScript/컴파일 그래프에서 분기가 재컴파일을 유발할 수 있음(추정)
- 함정: 통계 수집 중 스케일은 학습되지 않음 — 수집 스텝 수를 너무 길게 잡지 말 것
- 함정: stats = stats + 0. * self.value 로 수집 중에도 파라미터 기울기를 0 으로 만들어 DDP find_unused_parameters=True(매 스텝 그래프 순회 비용)를 피함

```
if self.counter < self.collect_stats_steps:
    ... new_counter = self.counter + 1
    if self.counter == 0: inplace_tensor_mul(self.buffer, clamped_stats.detach())
    else: inplace_momentum_update(self.buffer, clamped_stats.detach(), self.momentum, ...)
elif self.counter == self.collect_stats_steps:
    self.init_scale()   # 내부에서 inplace_tensor_mul(self.value.detach(), self.buffer)
```

