# dynamicslab/hydrogym 분석

## 개요
유체 제어 RL 벤치. 백엔드: Firedrake(FEM), MAIA(LBM/FV), NEK5000/NekRS, JAX·JAX-Fluids. 커밋 `11cf577`.

## 속도 주장
| 주장 | 출처 |
|---|---|
| 직접 Poisson 풀이가 BiCGStab보다 약 10~20배 빠름 | hydrogym/jax/solvers/channel_fd.py 모듈 docstring |
| M개 시뮬이 액션당 시뮬 1개 시간으로 M배 전이 | hydrogym/nekrs/multisim.py |

## 기법
1. **분리형 Poisson 직접 풀이** `_DirectPoisson.solve`: 수평 FFT → 모드별 수직 3중대각 Thomas(lax.scan 전/후진). 영모드는 행 교체 역행렬, pinned 압력은 양립 조건으로. fp32에서 안정.
2. **하위 스텝 scan** `envs/channel_fd.py` `lax.scan(body, st0, None, length=self.nsteps)`.
3. **상수 사전계산** `jax.ensure_compile_time_eval()` 로 고유값·역행렬을 tracer 밖에서.
4. **warm start + stop_gradient** `_solve_bicgstab`.
5. **MPMD 다중 시뮬 VecEnv** `nekrs/multisim.py`: step_async 전체 → step_wait 전체.
6. vmap/jit 래퍼 `jax/env_core.py`.

## 검증
DNSLab 희소 행렬을 반올림까지 재현(주장), 컨테이너 솔버 테스트 스크립트.

## 반면교사
fp32 BiCGStab은 breakdown/NaN → 거부. 0 우변 0/0.

## 출처
- https://github.com/dynamicslab/hydrogym/blob/11cf5773b7c39cdf866bc8caf385a0612337ec07/hydrogym/jax/solvers/channel_fd.py
- https://github.com/dynamicslab/hydrogym/blob/11cf5773b7c39cdf866bc8caf385a0612337ec07/hydrogym/jax/env_core.py
- https://github.com/dynamicslab/hydrogym/blob/11cf5773b7c39cdf866bc8caf385a0612337ec07/hydrogym/nekrs/multisim.py
