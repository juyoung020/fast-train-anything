# 활성은 토큰별(행), 가중치는 출력 채널별 absmax 대칭 스케일 — INT8 GEMM 바깥에서 행·열 스케일로 복원 (`per-token-per-channel-absmax-scaling`)

- 분류: `quantization`
- 병목: `numerical-drift`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [mit-han-lab/smoothquant](../../analyses/mit-han-lab__smoothquant.md)

- 근거: [smoothquant/fake_quant.py · quantize_activation_per_token_absmax / quantize_weight_per_channel_absmax](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/fake_quant.py)
- 학습에 쓰는 법: GEMM 출력에 행 스케일 x 열 스케일만 곱하면 되므로 에필로그 융합이 쉬운 양자화 입도
- 함정: per-tensor 정적 스케일은 속도가 가장 좋지만 정확도 손실이 큼(W8A8Linear 의 act_quant 옵션으로 비교)

```
scales = t.abs().max(dim=-1, keepdim=True)[0]
q_max = 2 ** (n_bits - 1) - 1
scales.clamp_(min=1e-5).div_(q_max)
t.div_(scales).round_().mul_(scales)
```

