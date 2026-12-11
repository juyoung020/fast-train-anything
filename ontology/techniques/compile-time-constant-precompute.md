# jax.ensure_compile_time_eval로 연산자 상수(고유값·역행렬)를 추적 밖에서 한 번만 계산 (`compile-time-constant-precompute`)

- 분류: `jit-compilation`
- 병목: `recompilation`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [dynamicslab/hydrogym](../../analyses/dynamicslab__hydrogym.md)

- 근거: [hydrogym/jax/solvers/channel_fd.py · ChannelFD._solve_direct](https://github.com/dynamicslab/hydrogym/blob/11cf5773b7c39cdf866bc8caf385a0612337ec07/hydrogym/jax/solvers/channel_fd.py)
- 학습에 쓰는 법: 관측 정규화 행렬·테이블 등 상수를 jit 안에서 처음 만들 때 tracer 누수 방지
- 함정: 첫 호출이 jit/grad 안이면 상수가 tracer로 새는 문제를 막기 위한 것

```
if self._direct is None:
    with jax.ensure_compile_time_eval():  # constants, never tracers
        self._direct = _DirectPoisson(self)
```

