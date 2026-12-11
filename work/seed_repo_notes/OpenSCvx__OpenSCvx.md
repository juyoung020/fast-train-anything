# OpenSCvx/OpenSCvx

- 분야: 연속 볼록화(SCvx) 궤적 최적화 / JAX

## 속도 주장
- 수치 없음

## 기법
- `solve_jax()`가 SCP 루프 전체를 `lax.while_loop`로 → `jax.vmap(problem.solve_jax)`로 여러 문제 일괄 풀이, `jit`·`grad` 적용 가능 (`docs/UnderTheHood/batching_jit_grad.md`, `vectorization_and_vmapping.md`)
- 볼록 부분문제: qpax 또는 CVXPYGen
- 항공기 예제: `examples/aircraft/dynamic_soaring.py`, `supersonic_time_to_climb.py`

## 주의할 점
- 문서 스스로 grad는 "best-effort, untested". `while_loop`는 역방향 미분 불가 → 실제로는 고정 길이 scan 필요 (추정)
