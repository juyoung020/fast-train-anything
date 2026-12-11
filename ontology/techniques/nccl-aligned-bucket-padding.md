# 파라미터 시작은 64원소 정렬, 버킷 끝은 lcm(DP, 128[, 2^16])로 패딩해 DP 균등 분할과 NCCL 대역폭 확보 (`nccl-aligned-bucket-padding`)

- 분류: `memory-layout`
- 병목: `communication`, `uncoalesced-access`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/Megatron-LM](../../analyses/NVIDIA__Megatron-LM.md)

- 근거: [megatron/core/optimizer/param_layout.py · pad_param_start / bucket_end_divisor](https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/optimizer/param_layout.py)
- 학습에 쓰는 법: 직접 짠 통신 버퍼도 정렬·DP 배수 패딩부터.

```
def bucket_end_divisor(data_parallel_world_size, pad_for_high_nccl_busbw):
    if pad_for_high_nccl_busbw:
        return math.lcm(data_parallel_world_size, 128, 2**16)
    return math.lcm(data_parallel_world_size, 128)
```

