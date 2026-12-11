# 시퀀스 작업량(24576·L + L²)을 Karmarkar-Karp 차분법으로 DP 랭크·마이크로배치에 균등 분할 (`karmarkar-karp-seqlen-balance`)

- 분류: `scheduling-batching`
- 병목: `load-imbalance`, `straggler`
- 사용 저장소: 2개

다른 이름: 마이크로배치 패킹 알고리즘 선택 — FFD(기본) 또는 Karmarkar-Karp / 시퀀스 작업량(24576·L + L²)을 Karmarkar-Karp 차분법으로 DP 랭크·마이크로배치에 균등 분할

## 사례

### [areal-project/AReaL](../../analyses/areal-project__AReaL.md)

- 근거: [docs/en/algorithms/sequence_packing.md · MicroBatchSpec.packing_algorithm](https://github.com/areal-project/AReaL/blob/792554ffe7a50fbcde5c66ab843eeb46737fffd2/docs/en/algorithms/sequence_packing.md)
- 학습에 쓰는 법: DP 랭크 간 토큰 수 균형으로 동기화 대기를 줄인다
- 함정: KK 는 O(n log n · k) 로 FFD 보다 비싸지만 균형이 더 좋음

```
mb_spec:
  max_tokens_per_mb: 8192
  packing_algorithm: kk    # Options: "ffd" (default), "kk"
```

### [verl-project/verl](../../analyses/verl-project__verl.md)

- 근거: [verl/utils/tensor/seqlen_balancing.py · karmarkar_karp](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/verl/utils/tensor/seqlen_balancing.py), [verl/utils/tensor/seqlen_balancing.py · calculate_workload](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/verl/utils/tensor/seqlen_balancing.py)
- 학습에 쓰는 법: 롤아웃 길이가 들쭉날쭉할 때 가장 느린 랭크(동기화 대기)를 줄인다
- 함정: 길이 합만 맞추면 긴 시퀀스의 L² 어텐션 비용 때문에 랭크 간 시간이 어긋남
- 함정: 계수는 7B(hidden 4096) 기준 보정값

```
FLOPs ≈ 12 * hidden_size² * seqlen + 2 * hidden_size * seqlen²
The constants are calibrated for a 7B model (hidden_size=4096), yielding:
workload ∝ 24576 * seqlen + seqlen²
return 24576 * seqlen_list + seqlen_list**2
```

