# Put sample numbers (1,2,3..) in packed rows' attention_mask and convert to cu_seqlens to block cross-sample attention (`neat-packing-segment-ids`)

- Category: `data-pipeline`
- Bottleneck: `compute-bound`, `correctness-risk`
- Repositories: 1

Also known as: Put sample numbers (1,2,3..) into the packed row's attention_mask and convert to cu_seqlens to block cross-sample attention

## Cases

### [hiyouga/LlamaFactory](../../analyses/hiyouga__LlamaFactory.md)

- Evidence: [src/llamafactory/model/model_utils/packing.py · get_seqlens_in_batch / get_unpad_data](https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/model/model_utils/packing.py)
- Use in training: Even when packed, samples do not see each other, removing padding without contamination
- Pitfalls: .item() and nonzero cause a host sync every step (estimated cost small)

```
# input [[1, 1, 2, 2, 2, 0], [1, 2, 2, 3, 3, 3]]  -> output [2, 3, 1, 2, 3]
max_num = torch.max(attention_mask).item()
cu_seqlens = F.pad(torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.int32), (1, 0))
```

