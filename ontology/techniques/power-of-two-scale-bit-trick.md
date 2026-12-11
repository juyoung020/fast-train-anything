# FP8 스케일을 2의 거듭제곱(UE8M0)으로 — log2 올림을 지수 비트 추출+가수 비영 검사, 2^n 을 (n+127)<<23 재해석으로 계산 (`power-of-two-scale-bit-trick`)

- 분류: `precision`
- 병목: `instruction-throughput`, `numerical-drift`
- 사용 저장소: 1개

## 사례

### [deepseek-ai/DeepSeek-V3.2-Exp](../../analyses/deepseek-ai__DeepSeek-V3.2-Exp.md)

- 근거: [inference/kernel.py · fast_log2_ceil, fast_pow2, fast_round_scale](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/87e509a2e5a100d221c97df52c6e8be7835f0057/inference/kernel.py)
- 학습에 쓰는 법: 2의 거듭제곱 스케일은 곱셈이 지수 덧셈이라 역양자화 오차가 없고 하드웨어 MX 형식과 호환.

```
bits_x = T.reinterpret("uint32", x)
exp_x = (bits_x >> 23) & 0xFF
man_bits = bits_x & ((1 << 23) - 1)
return T.Cast("int32", exp_x - 127 + T.if_then_else(man_bits != 0, 1, 0))
```

