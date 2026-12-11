# 어휘 차원을 TP 랭크로 나눈 로짓에서 최대·합·정답 로짓만 all-reduce해 전체 로짓 gather 없이 CE 계산 (`vocab-parallel-cross-entropy`)

- 분류: `parallelism-model`
- 병목: `activation-memory`, `communication`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/Megatron-LM](../../analyses/NVIDIA__Megatron-LM.md)

- 근거: [megatron/core/ops/loss/cross_entropy.py · VocabParallelCrossEntropy (calculate_logits_max, exp_logits_inplace)](https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/ops/loss/cross_entropy.py)
- 학습에 쓰는 법: 큰 출력층을 여러 GPU에 나눌 때 통신량을 행당 스칼라 몇 개로.

```
target_mask = (target < vocab_start_index) | (target >= vocab_end_index)
masked_target = target.clone() - vocab_start_index
masked_target[target_mask] = 0
```

