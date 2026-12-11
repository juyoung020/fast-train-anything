# 지배적 통신 커널의 시작 시각 편차로 느린 랭크 찾기 (`straggler-rank-detection`)

- 분류: `diagnose`
- 병목: `load-imbalance`, `straggler`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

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

