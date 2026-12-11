# 헤드라인 = 완전 케이스 수 / 캠페인 벽시계, 타이머는 전처리·H2D 전에 시작해 정규화·특징·모든 청크·역변환·결과 호스트 반환·동기화까지 포함 (`complete-case-throughput-protocol`)

- 분류: `measurement`
- 병목: `measurement-error`, `postprocessing-cost`, `preprocessing-cost`
- 사용 저장소: 1개

## 사례

### [FluidsBench/fluidsbench-submission](../../analyses/FluidsBench__fluidsbench-submission.md)

- 근거: [METHODOLOGY.md · timing_protocol=fluidsbench-complete-case-v1](https://github.com/FluidsBench/fluidsbench-submission/blob/b5c75604fdb9ad8bf0654dba8c28e146ef3d62af/METHODOLOGY.md)
- 학습에 쓰는 법: 학습·추론 처리량을 잴 때 전처리·후처리를 경계 안에 넣어야 실제 병목이 보이고, 커널만 빠른 착시를 막는다.
- 함정: 반복 사이에 모델 전용 전처리를 캐시해 일을 빼먹지 말 것
- 함정: 쿼리 배치·부분 메시·표면만 결과는 완전 결과와 다른 작업 — 섞어 비교 금지

```
3. Start the campaign timer with the benchmark's unprocessed case inputs in host
   memory, before any model-specific preprocessing or host-to-device transfer.
   Include normalization, features, every chunk/forward pass, inverse transforms,
   mapping to the required benchmark support, and transfer of the complete
   predictions back to host memory. Synchronize accelerators before stopping.
```

