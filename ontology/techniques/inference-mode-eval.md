# 평가 루프를 torch.inference_mode + 장치 상주 누적(보상·길이·done 마스크)으로 (`inference-mode-eval`)

- 분류: `postprocessing-reduction`
- 병목: `host-sync`, `postprocessing-cost`
- 사용 저장소: 1개

## 사례

### [google-deepmind/mujoco_playground](../../analyses/google-deepmind__mujoco_playground.md)

- 근거: [mujoco_playground/_src/benchmark.py · evaluate](https://github.com/google-deepmind/mujoco_playground/blob/6f0fd184bcc6e14d2cc30cb14a64b3fb0a16c918/mujoco_playground/_src/benchmark.py)
- 학습에 쓰는 법: 평가 에피소드 통계는 GPU 텐서에 누적하고 끝에 한 번만 읽는다.
- 함정: 평가에서는 torch_compile_mode 를 cuda 에서만

```
cumulative_rewards = torch.zeros(n_eval, dtype=torch.float32, device=device_str)
with torch.inference_mode():
  actions = policy(obs)
```

