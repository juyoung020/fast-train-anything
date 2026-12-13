# Sort by length only within buckets a few times the batch size to reduce padding (`length-bucketed-batching`)

- Category: `data-pipeline`
- Bottleneck: `compute-bound`, `dataloader-stall`
- Repositories: 1

## Cases

### [huggingface/peft](../../analyses/huggingface__peft.md)

- Evidence: [method_comparison/MetaMathQA/README.md · Bucketing (BucketIterator)](https://github.com/huggingface/peft/blob/4461435226634ddd12b788d5a28cad6cb0f9c412/method_comparison/MetaMathQA/README.md)
- Effect: claim: Batch 4, bucket 80 cuts training time 25%, training loss only slightly lower; source: method_comparison/MetaMathQA/README.md; conditions: MetaMathQA, Llama-3.2-3B
- Use in training: Reduces padding waste when batching variable-length episodes/sequences
- Pitfalls: Global sorting causes order bias (short first) → sort only inside buckets

