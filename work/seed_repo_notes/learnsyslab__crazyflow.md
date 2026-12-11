# learnsyslab/crazyflow

- 분야: 쿼드로터 / JAX (CPU·GPU), 미분 가능
- 라이선스: MIT, 별 218

## 무엇을 시뮬레이션하나
- 1차 원리(first-principles) 동역학 + 실측 비행 데이터로 맞춘 단순화 동역학 3종
- 기체 5종 (Crazyflie 2.x 여러 변형, Holybro X500) — 파라미터는 비행 로그 최소자승 식별 (`crazyflow/dynamics/utils/identification.py`)
- 물리 500 Hz, 자세 제어기, 로터 1차 동역학
- `n_worlds × n_drones` 이중 배치 (독립 환경 × 군집)

## 속도 주장
| 항목 | 값 |
|---|---|
| 원문 | "up to 914 M steps/s on an RTX 4090 (first-principles dynamics, 262 K worlds)" |
| 한 스텝 | 500 Hz Euler 적분 1회 + 자세 제어기 1회 + 로터 1차 동역학, float32 |
| 측정 코드 | `benchmark/main.py::profile_step` — `attitude_freq=freq=500`이라 `sim.step(1)`, `fps = n_steps*n_worlds/총시간` |
| 환산 | 914 M 드론 물리 스텝/s = 비행 시간 **1.83 M 기·초/s** (실시간 약 183만 배) |

주의:
- 스크립트는 월드 수를 10의 거듭제곱으로 늘리는데 README 표는 64, 1024, …, CPU 이름도 다름(README 7950X, `plot.py` i9-13900KF) → 표의 출처 스크립트를 코드로 확인 불가
- 매 스텝 `block_until_ready` → 디스패치 지연 포함 값. 작은 배치에서 GPU 1.2 M < CPU 3.3 M

## 속도를 낸 방법
- **스텝 전체 jit + 하위 스텝 `lax.scan`** (`crazyflow/sim/sim.py::build_step_fn`)
  ```python
  @partial(jax.jit, static_argnames="n_steps")
  def step(data, n_steps=1):
      data, _ = jax.lax.scan(single_step, data, length=n_steps, unroll=1)
  ```
  `unroll`을 키우면 스텝 사이 융합 ↑, 컴파일 시간 ↑
- **설정 분기를 trace 시점에 고정**: 제어 모드는 파이썬 `match`로 고르고 `pipeline = tuple(self.step_pipeline.values())` 스냅샷 → 커널에 모드 분기 없음
- **순수 pytree 상태** (`crazyflow/sim/data.py`, `flax.struct.dataclass`, `CORE_NDIM_KEY`로 모든 배열 `(n_worlds, n_drones, …)`)
- **분기 없는 마스크 리셋** (`crazyflow/utils.py::pytree_replace`: `jnp.where(broadcast_mask(mask, x.shape), y, x)`)
- **제어 주기를 마스크로** (`crazyflow/sim/functional.py::controllable`): 500 Hz 물리와 100 Hz 제어를 한 jit 안에서
- **충돌(MJX)은 필요할 때만 동기화** (`sim.py::requires_mujoco_sync`, `contacts()`/`render()` 호출 시만)
- **월드 축 다중 GPU 샤딩** (`crazyflow/sim/sharding.py`, `NamedSharding`, 파라미터는 복제)
- **정밀도 정책 명시**: 기본 float32, `freq > 10_000`이면 x64 요구 (`sim.py:128`)
- **적분기 선택**: 기본 `euler`, `rk4`·`symplectic_euler` (`crazyflow/sim/integration.py`)

## 검증
- `tests/fuzzing/test_mellinger.py`: hypothesis로 제어기를 실제 펌웨어 바인딩 `cffirmware`와 대조
- `tests/unit/test_gradients.py`: 기울기 테스트
- 벤치 위생: `benchmark/main.py::analyze_timings` — 워밍업 컴파일 후 측정, 최대/최소 시간비 10배 넘으면 "JIT 컴파일 중?" 경고

## 주의할 점
- MJX 충돌은 감지 전용, 동역학에 반영 안 됨
- `n_steps`가 static이라 값이 바뀌면 재컴파일
