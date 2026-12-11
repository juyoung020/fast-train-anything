# SM 클록이 기본 클록 대비 임계 아래면 샘플 버리고 회복 대기(지수 증가) (`throttle-aware-sample-discard`)

- 분류: `measurement`
- 병목: `measurement-error`
- 사용 저장소: 1개

## 사례

### [NVIDIA/nvbench](../../analyses/NVIDIA__nvbench.md)

- 근거: [nvbench/detail/measure_cold.cu · measure_cold_base::record_measurements (has_throttled, m_dynamic_throttle_recovery_delay)](https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/measure_cold.cu)
- 학습에 쓰는 법: 긴 학습 속도 비교 시 GPU 클록을 같이 기록하고, 클록이 떨어진 구간은 비교에서 제외
- 함정: 노트북·소비자 GPU는 열 스로틀로 대부분 샘플이 버려질 수 있어 타임아웃 경고

```
if (m_gpu_frequency.has_throttled(default_clock_rate, m_throttle_threshold)) {
  if (m_throttle_discard_count > 2)
    m_dynamic_throttle_recovery_delay += std::min(m_dynamic_throttle_recovery_delay * 1.5f, ...);
  ... sleep(recovery_delay); m_throttle_discard_count += 1; }
```

