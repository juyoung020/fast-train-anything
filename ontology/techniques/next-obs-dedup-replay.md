# optimize_memory_usage - next_obs 를 별도 저장하지 않고 obs[(i+1)%N] 로 재사용 (`next-obs-dedup-replay`)

- 분류: `memory-saving`
- 병목: `memory-capacity`
- 사용 저장소: 1개

## 사례

### [DLR-RM/stable-baselines3](../../analyses/DLR-RM__stable-baselines3.md)

- 근거: [stable_baselines3/common/buffers.py · ReplayBuffer.add / ReplayBuffer._get_samples](https://github.com/DLR-RM/stable-baselines3/blob/928637704bac7a3334a82c5f01b5f022d514384c/stable_baselines3/common/buffers.py)
- 학습에 쓰는 법: 이미지 관측 리플레이 메모리를 거의 절반으로 줄인다.
- 함정: handle_timeout_termination 과 함께 쓰면 버그라 금지(생성자 검사)
- 함정: psutil 로 가용 메모리 확인 후 경고

```
if self.optimize_memory_usage:
    next_obs = self._normalize_obs(self.observations[(batch_inds + 1) % self.buffer_size, env_indices, :], env)
```

