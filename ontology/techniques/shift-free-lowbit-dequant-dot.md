# 입력을 1/4·1/16·1/64로 미리 나눠 두고 가중치 바이트를 마스크만 해서 곱 — 비트 시프트 제거, 영점은 sum(x)·bias로 사후 보정 (`shift-free-lowbit-dequant-dot`)

- 분류: `quantization`
- 병목: `instruction-throughput`, `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [ml-explore/mlx](../../analyses/ml-explore__mlx.md)

- 근거: [mlx/backend/metal/kernels/quantized.h · load_vector / qdot](https://github.com/ml-explore/mlx/blob/245dac1470d9179e0de202fb14455556cbe539b4/mlx/backend/metal/kernels/quantized.h)
- 학습에 쓰는 법: 저비트 정책 추론(decode형 GEMV)에서 역양자화를 내적 밖 스칼라 두 번으로 몰아 대역폭 한계까지
- 함정: 1/64 같은 사전 스케일은 fp16 입력에서 작은 값 정밀도 손실 가능(추정)

```
x_thread[i] = x[i];
x_thread[i + 1] = x[i + 1] / 4.0f;     // 2비트: 두번째 값은 w&0x0c 로 4배 큰 채로 나옴
x_thread[i + 2] = x[i + 2] / 16.0f;
...
accum += (x_thread[4*i] * (w[i] & 0x03) + x_thread[4*i+1] * (w[i] & 0x0c) + ...);
return scale * accum + sum * bias;   // affine 역양자화를 내적 밖으로
```

