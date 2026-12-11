# 개체 쌍 n×n 충돌력을 이중 vmap 으로 계산하고 idx_b<=idx_a·비충돌 쌍은 select 로 0 (`pairwise-vmap-masked-forces`)

- 분류: `contact-collision`
- 병목: `algorithmic-complexity`, `branch-divergence`
- 사용 저장소: 1개

## 사례

### [bold-lab-ai/JaxMARL](../../analyses/bold-lab-ai__JaxMARL.md)

- 근거: [jaxmarl/environments/mpe/simple.py · SimpleMPE._apply_environment_force (__env_force_outer/__env_force_inner), _get_collision_force](https://github.com/bold-lab-ai/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/environments/mpe/simple.py)
- 학습에 쓰는 법: 개체 수가 작은(수십) 다중 에이전트 환경은 O(n²) 전쌍 vmap + 마스크가 가장 단순하고 빠른 GPU 구현
- 함정: 대칭 쌍의 절반을 계산 후 버림 — n 이 크면 상삼각 인덱스 목록으로 계산량 절반(추정)
- 함정: select 는 양쪽을 모두 계산하므로 dist=0(같은 개체) 에서 0 나눗셈 NaN 이 생기면 기울기가 오염될 수 있음

```
skip = idx_b <= idx_a
collision_force = self._get_collision_force(idx_a, idx_b, state)
xx = jax.lax.select(skip, l_a, collision_force)
penetration = jnp.logaddexp(0, -(dist - dist_min) / k) * k   # 부드러운 침투
```

