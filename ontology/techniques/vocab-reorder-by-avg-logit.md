# 평균 로짓으로 어휘를 정렬해 무시 가능 원소를 같은 블록에 모아 블록 건너뛰기 비율 상승 (`vocab-reorder-by-avg-logit`)

- 분류: `sparsity`
- 병목: `compute-bound`
- 사용 저장소: 1개

## 사례

### [apple-aiml-research/ml-cross-entropy](../../analyses/apple-aiml-research__ml-cross-entropy.md)

- 근거: [cut_cross_entropy/cce.py · sort_logit_avg / LinearCrossEntropyFunction.backward](https://github.com/apple-aiml-research/ml-cross-entropy/blob/3de376c106a1916bc5e1b619f9c77c87a461ee1c/cut_cross_entropy/cce.py)
- 학습에 쓰는 법: 블록 희소성 기반 건너뛰기는 데이터 재배치로 블록을 균일하게 만들 때 효과가 커진다

```
def sort_logit_avg(logit_avg: torch.Tensor) -> torch.Tensor:
    return torch.argsort(logit_avg).to(torch.int32)
if logit_avg is not None:
    vocab_ordering = sort_logit_avg(logit_avg)
```

