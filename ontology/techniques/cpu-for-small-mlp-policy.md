# MLP 정책 온폴리시 학습은 CPU 권장(GPU 사용 시 경고) (`cpu-for-small-mlp-policy`)

- 분류: `algo-selection`
- 병목: `launch-overhead`, `low-occupancy`, `pcie-transfer`
- 사용 저장소: 1개

## 사례

### [DLR-RM/stable-baselines3](../../analyses/DLR-RM__stable-baselines3.md)

- 근거: [stable_baselines3/common/on_policy_algorithm.py · OnPolicyAlgorithm.__init__](https://github.com/DLR-RM/stable-baselines3/blob/928637704bac7a3334a82c5f01b5f022d514384c/stable_baselines3/common/on_policy_algorithm.py)
- 학습에 쓰는 법: 정책이 작고 환경이 CPU 면 장치를 CPU 로 두거나, 반대로 환경까지 GPU 로 옮겨 전송을 없앤다(혼합 금지).
- 함정: 환경이 CPU NumPy 이고 배치가 작으면 GPU 런치·전송 오버헤드가 연산보다 큼

```
"but it is primarily intended to run on the CPU when not using a CNN policy "
"Note: The model will train, but the GPU utilization will be poor and "
"the training might take longer than on CPU."
```

