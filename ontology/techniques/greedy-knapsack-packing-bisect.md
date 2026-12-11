# 전처리에서 길이 정렬 후 이분 탐색으로 남은 용량에 맞는 가장 긴 샘플을 골라 채우는 그리디 냅색 패킹 (`greedy-knapsack-packing-bisect`)

- 분류: `preprocessing-reduction`
- 병목: `compute-bound`, `preprocessing-cost`
- 사용 저장소: 1개

## 사례

### [hiyouga/LlamaFactory](../../analyses/hiyouga__LlamaFactory.md)

- 근거: [src/llamafactory/data/processor/processor_utils.py · greedy_knapsack / search_for_fit](https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/processor/processor_utils.py), [src/llamafactory/data/processor/supervised.py · PackedSupervisedDatasetProcessor.preprocess_dataset](https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/processor/supervised.py)
- 학습에 쓰는 법: 학습 전에 시퀀스를 cutoff_len 행으로 미리 묶어 런타임 패딩·정렬을 없앤다
- 함정: 패킹은 데이터셋 전처리(오프라인)에서 한 번 — 학습 중 비용 없음

```
numbers.sort()  # sort numbers in ascending order for binary search
index = bisect.bisect(numbers, capacity)
return -1 if index == 0 else (index - 1)
```

