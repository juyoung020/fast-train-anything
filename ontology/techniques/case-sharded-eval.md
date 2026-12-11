# 평가 케이스를 (rank, world_size) 로 나눠 실행 후 결과 dict 병합 (`case-sharded-eval`)

- 분류: `parallelism-data`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/physicsnemo-cfd](../../analyses/NVIDIA__physicsnemo-cfd.md)

- 근거: [physicsnemo/cfd/evaluation/benchmarks/distributed_utils.py · shard_tuple, merge_benchmark_result_shards](https://github.com/NVIDIA/physicsnemo-cfd/blob/06846c9fbc08b8e82551841897b5294f7e5ef82d/physicsnemo/cfd/evaluation/benchmarks/distributed_utils.py)
- 학습에 쓰는 법: 여러 GPU 로 평가 데이터셋을 나눠 돌리고 지표만 합친다.
- 함정: 미사용 UQ 지표 NaN 자리표시 유지(병합 시 키 불일치 방지)

