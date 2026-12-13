# Greedy knapsack packing in preprocessing: sort by length, bisect for the longest sample fitting the remaining capacity (`greedy-knapsack-packing-bisect`)

- Category: `preprocessing-reduction`
- Bottleneck: `compute-bound`, `preprocessing-cost`
- Repositories: 1

Also known as: Greedy knapsack packing at preprocessing; sort by length, then binary-search the longest sample that fits the remaining capacity

## Cases

### [hiyouga/LlamaFactory](../../analyses/hiyouga__LlamaFactory.md)

- Evidence: [src/llamafactory/data/processor/processor_utils.py · greedy_knapsack / search_for_fit](https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/processor/processor_utils.py), [src/llamafactory/data/processor/supervised.py · PackedSupervisedDatasetProcessor.preprocess_dataset](https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/processor/supervised.py)
- Use in training: Pre-pack sequences into cutoff_len rows before training to remove runtime padding/sorting
- Pitfalls: Packing runs once in dataset preprocessing (offline); no cost during training

```
numbers.sort()  # sort numbers in ascending order for binary search
index = bisect.bisect(numbers, capacity)
return -1 if index == 0 else (index - 1)
```

