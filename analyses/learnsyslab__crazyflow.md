# learnsyslab/crazyflow

- 커밋 `e9d5f322`, Python/JAX, MIT, 별 218. 배치·미분 가능 쿼드로터 시뮬.
- relevance: core.

## 속도 주장
| n_worlds | CPU(7950X) | GPU(RTX 4090) |
|---|---|---|
| 64 | 3.3 M | 1.2 M |
| 1 024 | 9.2 M | 18.7 M |
| 16 384 | 11.9 M | 257 M |
| 65 536 | 15.6 M | 678 M |
| 262 144 | 12.6 M | 914 M |
- 한 스텝 = 500 Hz Euler 물리 + 자세 제어 + 로터 1차, fp32. 914M/500 = 1.83M 기·초/s.
- 주의: 반복마다 `block_until_ready`(디스패치 지연 포함).

## 기법
### 1. jit + scan (`jit-whole-step`, `substeps-in-kernel`)
```python
pipeline = tuple(self.step_pipeline.values())
@partial(jax.jit, static_argnames="n_steps")
def step(data, n_steps=1):
    data, _ = jax.lax.scan(single_step, data, length=n_steps, unroll=1)
```
### 2. 분기 제거 (`compile-time-branching`, `mask-instead-of-branch`)
- 파이프라인 튜플 스냅샷, `pytree_replace`의 `jnp.where`, `controllable` 제어 주기 마스크.
### 3. 리셋 파이프라인 jit (`ic-pool-masked-reset`)
- `DroneEnv`: 랜덤화 함수를 `reset_pipeline`에 넣고 NEXT_STEP 자동 리셋, `_marked_for_reset` 장치 배열.
### 4. 지연 동기화 (`lazy-auxiliary-compute`), 샤딩 (`world-axis-sharding`), 정밀도 (`fp32-default`)
### 5. 식별 동역학 (`system-id-from-flight-logs`)

## 검증·측정
- hypothesis 퍼징으로 펌웨어 Mellinger 대조, 기울기 테스트.
- `benchmark/main.py::analyze_timings`: max/min > 10이면 JIT 혼입 경고.

## 반면교사
- 작은 배치에선 GPU가 CPU보다 느림(64 worlds), 반복마다 동기화한 측정.

## 출처
- https://github.com/learnsyslab/crazyflow/blob/e9d5f32243830e0c4d779fca11ee0e3051765486/crazyflow/sim/sim.py
- https://github.com/learnsyslab/crazyflow/blob/e9d5f32243830e0c4d779fca11ee0e3051765486/crazyflow/utils.py
- https://github.com/learnsyslab/crazyflow/blob/e9d5f32243830e0c4d779fca11ee0e3051765486/crazyflow/envs/drone_env.py
- https://github.com/learnsyslab/crazyflow/blob/e9d5f32243830e0c4d779fca11ee0e3051765486/crazyflow/sim/sharding.py
- https://github.com/learnsyslab/crazyflow/blob/e9d5f32243830e0c4d779fca11ee0e3051765486/benchmark/main.py
- https://github.com/learnsyslab/crazyflow/blob/e9d5f32243830e0c4d779fca11ee0e3051765486/tests/fuzzing/test_mellinger.py
