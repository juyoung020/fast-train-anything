# google-deepmind/dm_control

## 개요
MuJoCo 위 제어 스위트, Composer(엔티티 조립 과제), MJCF 편집기, 명명 인덱싱(`physics.named.data.qpos['hinge']`). CPU 단일 환경. 고속화 경로(GPU, 배치)는 없지만 파이썬 오버헤드 절감 장치가 있다.

## 속도 주장
없음.

## 기법
1. **하위 스텝 C 호출 1회** (`mujoco/engine.py::Physics.step`): `mj_step(model, data, nstep)`. legacy_step은 `mj_step2 → mj_step(n-1) → mj_step1`로 관측 동기화.
2. **빈 훅 생략** (`composer/environment.py::_callable_is_trivial`): 바이트코드가 빈 함수와 같으면 등록 안 함.
3. **재컴파일 생략** (`recompile_mjcf_every_episode=False`): 모델 불변이면 리셋 시 MJCF 컴파일 생략.
4. **관측별 갱신 주기·지연** (`composer/observation/updater.py`).
5. **발산 가드** (`check_invalid_state`, `PhysicsError`).

## 검증·측정
스위트 테스트(결정성·스펙), 렌더 골든 프레임(`mujoco/testing/generate_frames.py`).

## 반면교사
Composer는 하위 스텝마다 파이썬 훅 → 1번 이득 상실.

## 출처
- https://github.com/google-deepmind/dm_control/blob/21a9dec6f27944d357ac10dd67188de049e6ac70/dm_control/mujoco/engine.py
- https://github.com/google-deepmind/dm_control/blob/21a9dec6f27944d357ac10dd67188de049e6ac70/dm_control/rl/control.py
- https://github.com/google-deepmind/dm_control/blob/21a9dec6f27944d357ac10dd67188de049e6ac70/dm_control/composer/environment.py
- https://github.com/google-deepmind/dm_control/blob/21a9dec6f27944d357ac10dd67188de049e6ac70/dm_control/composer/observation/updater.py
