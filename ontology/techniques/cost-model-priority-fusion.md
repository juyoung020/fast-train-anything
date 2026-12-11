# 생산자를 모든 소비자에 융합했을 때 절약되는 예상 실행시간(unfused-fused)을 우선순위로 탐욕 융합, 이웃 우선순위 동적 갱신 (`cost-model-priority-fusion`)

- 분류: `kernel-fusion`
- 병목: `launch-overhead`, `memory-bandwidth`, `memory-roundtrip`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [openxla/xla](../../analyses/openxla__xla.md)

- 근거: [xla/backends/gpu/hlo/transforms/fusion/priority_fusion.cc · PriorityFusionQueue / CalculatePriorityForIneligibleProducerAsync](https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/backends/gpu/hlo/transforms/fusion/priority_fusion.cc)
- 학습에 쓰는 법: JAX 학습 스텝은 이 패스가 자동 처리 — 사용자 쪽에선 큰 연산 앞 브로드캐스트를 피해 융합 이득을 남긴다
- 함정: 우선순위가 음수면 융합하지 않음 — 재계산 비용이 큰 생산자(브로드캐스트 후 큰 연산)는 복제 융합이 손해
- 함정: 우선순위 계산을 스레드풀에서 비동기 병렬로(컴파일 시간), 결과는 fusion_analysis_cache 로 재사용

```
// the priority of a producer is the benefit in
// performance when fusing it to all of its fusible users. We greedily pick the
// max-benefit producer to fuse, and update the estimated benefits of the fused
// nodes and their operands.
return run_times.time_unfused - run_times.time_fused;
```

