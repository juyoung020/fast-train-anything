# FA4 — 행 최대가 임계(log2 단위)보다 적게 오르면 O 재스케일 생략(rescale_threshold) (`conditional-softmax-rescale`)

- 분류: `divergence`
- 병목: `instruction-throughput`
- 사용 저장소: 1개

## 사례

### [Dao-AILab/flash-attention](../../analyses/Dao-AILab__flash-attention.md)

- 근거: [flash_attn/cute/softmax.py · update_row_max (rescale_threshold)](https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/flash_attn/cute/softmax.py), [flash_attn/cute/flash_fwd_sm100.py · Note [Low Precision Scaling]](https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/flash_attn/cute/flash_fwd_sm100.py)
- 학습에 쓰는 법: 누적 정규화가 있는 스트리밍 커널에서 정규화 상수 갱신을 임계 기반으로 줄인다
- 함정: 지연된 max 때문에 P 가 2^(max_offset+threshold) 까지 커질 수 있어 저정밀(FP8) 형 최대값 포화 주의(#2716 주석)

```
if cutlass.const_expr(self.rescale_threshold > 0.0):
    if acc_scale_ >= -self.rescale_threshold:   # 최대 변화가 작으면 이전 max 유지, 재스케일 생략
```

