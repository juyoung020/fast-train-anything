# 축소 블록·워프 수를 크기 힌트에서 계산(스레드당 최소 8원소, r>8192면 최대 32워프) (`reduction-launch-heuristics`)

- 분류: `registers-occupancy`
- 병목: `low-occupancy`, `register-pressure`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [pytorch/pytorch](../../analyses/pytorch__pytorch.md)

- 근거: [torch/_inductor/runtime/triton_heuristics.py · triton_config_reduction / _num_warps](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/runtime/triton_heuristics.py)
- 학습에 쓰는 법: 직접 짠 축소 커널의 시작 설정 공식으로 그대로 쓴다
- 함정: register_intensive 커널은 워프 상한을 절반으로

```
if reduction_hint == ReductionHint.INNER:
    # r is contiguous, ensure at least 8 elements per thread
    num_warps = r // 128
else:
    num_warps = total_numel() // 128
max_num_warps = 16 if r <= 8192 else 32
```

