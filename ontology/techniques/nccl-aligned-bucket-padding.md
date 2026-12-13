# Align parameter starts to 64 elements, pad bucket ends to lcm(DP, 128[, 2^16]) for even DP split and NCCL bandwidth (`nccl-aligned-bucket-padding`)

- Category: `memory-layout`
- Bottleneck: `communication`, `uncoalesced-access`
- Repositories: 1

Also known as: Align parameter starts to 64 elements and pad bucket ends to lcm(DP, 128[, 2^16]) to get an even DP split and NCCL bandwidth

## Cases

### [NVIDIA/Megatron-LM](../../analyses/NVIDIA__Megatron-LM.md)

- Evidence: [megatron/core/optimizer/param_layout.py · pad_param_start / bucket_end_divisor](https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/optimizer/param_layout.py)
- Use in training: Even hand-written communication buffers should start with alignment and DP-multiple padding.

```
def bucket_end_divisor(data_parallel_world_size, pad_for_high_nccl_busbw):
    if pad_for_high_nccl_busbw:
        return math.lcm(data_parallel_world_size, 128, 2**16)
    return math.lcm(data_parallel_world_size, 128)
```

