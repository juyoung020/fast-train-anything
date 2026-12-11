# 지연을 전체 latency·장치 실행 시간·큐 대기 시간으로 나눠 평균·표준편차·횟수 기록 (`latency-split-queue-device`)

- 분류: `diagnose`
- 병목: `gpu-idle`, `measurement-error`
- 사용 저장소: 1개

## 사례

### [DEEPX-AI/dx_rt](../../analyses/DEEPX-AI__dx_rt.md)

- 근거: [lib/include/dxrt/inference_engine.h · GetLatencyMean / GetNpuInferenceTimeMean / GetQueueWaitTimeMean](https://github.com/DEEPX-AI/dx_rt/blob/9b815efa31c1f81440e7ee3c79ba85a5bd28ca1a/lib/include/dxrt/inference_engine.h)
- 학습에 쓰는 법: 추론·학습 스텝 시간을 장치 실행·대기·전후처리로 쪼개 기록해 병목 위치를 먼저 찾는다
- 함정: 전체 지연 ≫ NPU 시간이면 병목은 전송·전후처리·큐 — NPU 최적화로는 안 줄어듦

```
double GetLatencyMean() const;
double GetNpuInferenceTimeMean() const;
double GetQueueWaitTimeMean() const;
double GetLatencyStdDev() const;
```

