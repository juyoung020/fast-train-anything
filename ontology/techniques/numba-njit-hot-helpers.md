# 작은 핫 수식(추력·토크, 회전행렬)만 numba njit 정적 함수로 분리 (`numba-njit-hot-helpers`)

- 분류: `jit-compilation`
- 병목: `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [jjshoots/PyFlyt](../../analyses/jjshoots__PyFlyt.md)

- 근거: [PyFlyt/core/utils/compile_helpers.py · jitter](https://github.com/jjshoots/PyFlyt/blob/0b99e281aeb12a0ac070c1db89335f6ba06d65a6/PyFlyt/core/utils/compile_helpers.py), [PyFlyt/core/abstractions/motors.py · Motors._jitted_compute_thrust_torque](https://github.com/jjshoots/PyFlyt/blob/0b99e281aeb12a0ac070c1db89335f6ba06d65a6/PyFlyt/core/abstractions/motors.py), [PyFlyt/pz_envs/fixedwing_envs/ma_fixedwing_base_env.py · MAFixedwingBaseEnv._jitted_compute_unit_rotation_forward](https://github.com/jjshoots/PyFlyt/blob/0b99e281aeb12a0ac070c1db89335f6ba06d65a6/PyFlyt/pz_envs/fixedwing_envs/ma_fixedwing_base_env.py)
- 학습에 쓰는 법: CPU 환경에서 순수 numpy 수식만 njit 으로 감싸 파이썬 오버헤드를 줄이는 최소 침습 방법
- 함정: [..., 0] 을 squeeze 대신 쓰는 등 numba 호환 문법 제약
- 함정: 함수 바깥 루프(기체별 applyExternalForce 호출)는 여전히 파이썬이라 이득 제한(추정)

```
def jitter(func, **kwargs):
    return nb.njit(func, **kwargs)
@staticmethod
@jitter
def _jitted_compute_thrust_torque(rotation, throttle, max_rpm, ...):
```

