# 지배적 통신 커널의 시작 시각 편차로 느린 랭크 찾기 (`straggler-rank-detection`)

- 분류: `diagnose`
- 병목: `load-imbalance`, `straggler`
- 사용 저장소: 3개

다른 이름: CUDA 이벤트 타이머로 랭크별 구간 시간 히트맵, 느린 호스트(0.5%) 제거 · GC 같은 소프트웨어 straggler 제거 / 노드 내 GPU별 같은 행렬곱 처리량을 비교해 느린 GPU 찾기 / 지배적 통신 커널의 시작 시각 편차로 느린 랭크 찾기

## 사례

### [facebookresearch/HolisticTraceAnalysis](../../analyses/facebookresearch__HolisticTraceAnalysis.md)

- 근거: [hta/analyzers/straggler.py · _compute_normalized_start_time_of_significant_comm_kernels](https://github.com/facebookresearch/HolisticTraceAnalysis/blob/6bdc67c9cabf4ed73b380d50d7c1b04d5991b71a/hta/analyzers/straggler.py)
- 학습에 쓰는 법: 다중 GPU RL·LLM 학습에서 특정 랭크 데이터로더·열 스로틀 문제를 찾는 1차 지표
- 함정: 블로킹 집합 통신은 모두 같은 시각에 끝난다는 가정. 늦게 시작한 랭크가 범인

```
# 1) 이터 평균의 1% 넘는 통신 커널만, 2) 스트림별 마지막 커널,
# 3) 랭크 간 표준편차가 가장 큰 스트림-커널 조합의 시작 시각을 지표로
comm_op_ids = [sym_map[s] for s in sym_table if s.startswith("ncclKernel")]
```

### [ref/bytedance](../../analyses/ref__bytedance.md)

- 근거: [https://arxiv.org/abs/2402.15627 · Straggler](https://github.com/ref/bytedance/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2402.15627)
- 효과: claim: 느린 호스트 제거 +0.7% MFU; source: https://arxiv.org/abs/2402.15627; conditions: ''
- 학습에 쓰는 법: 대규모에서 가장 느린 랭크가 전체를 결정.
- 함정: 파이썬 GC 가 reduce-scatter 시점을 어긋나게 함 — 수동 GC

### [stas00/ml-engineering](../../analyses/stas00__ml-engineering.md)

- 근거: [compute/accelerator/benchmarks/gpu-straggler-finder.py · gpu-straggler-finder](https://github.com/stas00/ml-engineering/blob/7b17635e552bbdb6625509951bd1f8afc9900676/compute/accelerator/benchmarks/gpu-straggler-finder.py)
- 학습에 쓰는 법: 다중 GPU 학습 전에 GPU별 실측 TFLOPS 편차를 확인해 불량 GPU 제외

