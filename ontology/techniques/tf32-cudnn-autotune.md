# TF32 matmul 허용과 cuDNN 오토튠을 켜서 합성곱·행렬곱 가속 (`tf32-cudnn-autotune`)

- 분류: `precision`
- 병목: `memory-bandwidth`
- 사용 저장소: 1개

다른 이름: torch float32 matmul 'high'(TF32) + cudnn.benchmark 켜기

## 사례

### [google-deepmind/mujoco_playground](../../analyses/google-deepmind__mujoco_playground.md)

- 근거: [mujoco_playground/_src/xpu.py · configure_torch_backends](https://github.com/google-deepmind/mujoco_playground/blob/6f0fd184bcc6e14d2cc30cb14a64b3fb0a16c918/mujoco_playground/_src/xpu.py)
- 학습에 쓰는 법: PPO 정책·가치망 학습은 TF32 와 cuDNN 자동 튜닝을 켠다.
- 함정: TF32 는 정책망 정밀도 약간 손실 — 물리 쪽은 Warp fp32 그대로

```
torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark = True
```

