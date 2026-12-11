# 배치 크기를 2배씩 키워 짧게 돌려 처리량(예제/초)이 배치에 비례하는 상한을 찾고, 스텝 수가 더 줄어드는 가장 큰 배치를 고른다(그 이상은 병목 진단) (`throughput-scaling-batch-size-selection`)

- 분류: `scheduling-batching`
- 병목: `communication`, `dataloader-stall`, `gpu-idle`
- 사용 저장소: 1개

## 사례

### [google-research/tuning_playbook](../../analyses/google-research__tuning_playbook.md)

- 근거: [README.md · Determining the feasible batch sizes and estimating training throughput](https://github.com/google-research/tuning_playbook/blob/7554a51f5d3002ba90308d39701b586f5a9b962e/README.md), [README.md · Choosing the batch size to minimize training time](https://github.com/google-research/tuning_playbook/blob/7554a51f5d3002ba90308d39701b586f5a9b962e/README.md)
- 학습에 쓰는 법: env 수·롤아웃 길이(=배치)를 정할 때 SPS 가 배치에 비례하지 않는 지점이 곧 동기화·IO 병목 신호 — 그 지점에서 병목을 고치거나 배치를 멈춘다.
- 함정: Gradient accumulation 은 처리량 이득이 없다 — 응용 작업에선 피하라고 명시
- 함정: 배치를 바꾸면 lr·모멘텀 등 거의 모든 옵티마이저 하이퍼파라미터를 다시 튜닝해야 비교가 공정
- 함정: 임계 배치 크기(critical batch) 이후엔 스텝 수가 줄지 않아 큰 배치는 낭비

```
training throughput = (# examples processed per second)
time per step = (batch size) / (training throughput)
When the accelerators aren't yet saturated, if the batch size doubles, the
training throughput should also double ... If this is not the case then the
training pipeline has a bottleneck such as I/O or synchronization
```

