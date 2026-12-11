# GPU 유휴 시간을 호스트 대기·커널 간 지연·기타로 분류 (`gpu-idle-time-taxonomy`)

- 분류: `diagnose`
- 병목: `host-sync`, `launch-overhead`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [facebookresearch/HolisticTraceAnalysis](../../analyses/facebookresearch__HolisticTraceAnalysis.md)

- 근거: [hta/analyzers/breakdown_analysis.py · BreakdownAnalysis._analyze_idle_time_for_stream](https://github.com/facebookresearch/HolisticTraceAnalysis/blob/6bdc67c9cabf4ed73b380d50d7c1b04d5991b71a/hta/analyzers/breakdown_analysis.py), [hta/analyzers/breakdown_analysis.py · BreakdownAnalysis._get_idle_time_for_kernels](https://github.com/facebookresearch/HolisticTraceAnalysis/blob/6bdc67c9cabf4ed73b380d50d7c1b04d5991b71a/hta/analyzers/breakdown_analysis.py)
- 학습에 쓰는 법: RL 롤아웃 루프 트레이스에서 host_wait 비중이 크면 CUDA Graph·파이썬 제거, kernel_wait가 크면 커널 융합부터
- 함정: 유휴 시간 = (마지막 커널 끝-첫 커널 시작) - 병합된 커널 구간 합. 여러 스트림 겹침은 병합해야 이중 계산을 피함
- 함정: 마지막 프로파일러 이터레이션은 잘려 있어 제외

```
gpu_kernels_s["idle_interval"] = gpu_kernels_s["ts"] - gpu_kernels_s["prev_end_ts"]
# 런치 API 호출 시각이 직전 커널 종료보다 늦으면 CPU가 큐를 못 채운 것
is_host_wait = gpu_kernels_s["ts_runtime"] > gpu_kernels_s["prev_end_ts"]
# 간격이 임계값보다 짧으면 런치 오버헤드
is_kernel_kernel_delay = ~is_host_wait & (gpu_kernels_s["idle_interval"] < consecutive_kernel_delay)
```

