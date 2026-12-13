# Sort vocabulary by mean logit to cluster negligible entries in the same blocks, raising block-skip rate (`vocab-reorder-by-avg-logit`)

- Category: `sparsity`
- Bottleneck: `compute-bound`
- Repositories: 1

Also known as: Sort the vocabulary by mean logit to gather negligible elements into the same blocks, raising block-skip ratio

## Cases

### [apple-aiml-research/ml-cross-entropy](../../analyses/apple-aiml-research__ml-cross-entropy.md)

- Evidence: [cut_cross_entropy/cce.py · sort_logit_avg / LinearCrossEntropyFunction.backward](https://github.com/apple-aiml-research/ml-cross-entropy/blob/3de376c106a1916bc5e1b619f9c77c87a461ee1c/cut_cross_entropy/cce.py)
- Use in training: Block-sparsity-based skipping gains more when data is reordered to make blocks uniform

```
def sort_logit_avg(logit_avg: torch.Tensor) -> torch.Tensor:
    return torch.argsort(logit_avg).to(torch.int32)
if logit_avg is not None:
    vocab_ordering = sort_logit_avg(logit_avg)
```

