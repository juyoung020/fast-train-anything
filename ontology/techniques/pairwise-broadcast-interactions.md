# 다중 에이전트 상호 판정(거리·각도·명중)을 [n,n] 브로드캐스트 한 번으로 (`pairwise-broadcast-interactions`)

- 분류: `vectorization`
- 병목: `algorithmic-complexity`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [jjshoots/PyFlyt](../../analyses/jjshoots__PyFlyt.md)

- 근거: [PyFlyt/pz_envs/fixedwing_envs/ma_fixedwing_dogfight_env.py · MAFixedwingDogfightEnv._compute_combat_state](https://github.com/jjshoots/PyFlyt/blob/0b99e281aeb12a0ac070c1db89335f6ba06d65a6/PyFlyt/pz_envs/fixedwing_envs/ma_fixedwing_dogfight_env.py)
- 학습에 쓰는 법: 공중전·군집 보상에서 에이전트 쌍 루프 대신 [n,n] 텐서로 조준 원뿔·사거리·추격 판정
- 함정: 대각선에 NaN(자기 자신과 거리 0) — 코드 주석이 하류 전파 경고

```
separation = self.attitudes[None, :, -1, :] - self.attitudes[:, None, -1, :]
current_distances = np.linalg.norm(separation, axis=-1)
current_angles = np.arccos(np.sum(separation * forward_vecs[:, None, :], axis=-1) / current_distances)
current_hits = in_cone & in_range & chasing
```

