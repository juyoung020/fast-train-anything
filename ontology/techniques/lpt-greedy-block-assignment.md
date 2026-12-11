# 블록을 비용 내림차순 정렬 후 힙으로 가장 덜 찬 랭크에 배정(LPT), 비용은 64B 정렬 메모리 또는 차원 다항식 (`lpt-greedy-block-assignment`)

- 분류: `multi-device`
- 병목: `load-imbalance`, `straggler`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [facebookresearch/optimizers](../../analyses/facebookresearch__optimizers.md)

- 근거: [distributed_shampoo/utils/shampoo_utils.py · distribute_buffer_sizes](https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/utils/shampoo_utils.py), [distributed_shampoo/utils/load_balancing_utils.py · PolynomialComputationalCostModel](https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/utils/load_balancing_utils.py)
- 학습에 쓰는 법: 랭크마다 다른 크기 작업(전처리·직교화)을 나눌 때 가장 느린 랭크 시간을 최소화.
- 함정: 메모리 비용 기본, 계산 비용(차원별 polyval 합, 예 n³)은 선택 — 역근 시간이 지배적이면 계산 모델로

```
for index, block_cost in sorted(enumerate(param_block_costs), key=itemgetter(1), reverse=True):
    min_load, gi = heapq.heappop(allocated_load_sizes)
    heapq.heappush(allocated_load_sizes, (min_load + block_cost, gi))
    param_block_ranks[index] = gi
```

