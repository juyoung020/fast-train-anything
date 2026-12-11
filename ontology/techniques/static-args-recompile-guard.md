# 모양·dtype·정적 인자 값으로 그래프 캐시 (`static-args-recompile-guard`)

- 분류: `jit-compilation`
- 병목: `recompilation`
- 사용 저장소: 3개

다른 이름: C++ jit 캐시(8192) + static_argnums, 형태·dtype 고정 / static 인자·캐시로 재컴파일 방지 / 모양·dtype·정적 인자 값으로 그래프 캐시

## 사례

### [PineTreeLabs/archimedes](../../analyses/PineTreeLabs__archimedes.md)

- 근거: [src/archimedes/_core/_function/_compile.py · FunctionCache._specialize](https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/_core/_function/_compile.py)
- 학습에 쓰는 법: 배치 크기·지평선 길이를 고정해 재추적을 막는다
- 함정: 해시 불가 정적 인자는 str() 로 키를 만듦 — 큰 배열이면 키 생성이 느리고 충돌 위험(추정)
- 함정: 모양이 계속 바뀌면 재추적과 메모리 증가(docs/source/gotchas.md)

```
# The key is a tuple of the argument types and the static arguments
# Only hashable objects and NumPy arrays are allowed as static arguments
static_arg_keys = tuple(
    arg if isinstance(arg, Hashable) else str(arg) for arg in static_args
```

### [arriemeijer-creator/AeroJAX](../../analyses/arriemeijer-creator__AeroJAX.md)

- 근거: [solver/pure_functions/step.py · step_pure](https://github.com/arriemeijer-creator/AeroJAX/blob/9e4fa16d5faa7b711ed546be19afad5806562430/solver/pure_functions/step.py), [README.md · Live parameter updates](https://github.com/arriemeijer-creator/AeroJAX/blob/9e4fa16d5faa7b711ed546be19afad5806562430/README.md)
- 학습에 쓰는 법: 커리큘럼·도메인 랜덤화 값은 동적 인자로, 구조 선택만 static으로 두어 재컴파일 없이 바꿈.
- 함정: 스킴·솔버 선택처럼 드물게 바뀌는 것만 static, nu·dt 등 연속값은 동적 인자로

```
The solver checks for changes each timestep and only re-compiles when necessary.
```

### [jax-ml/jax](../../analyses/jax-ml__jax.md)

- 근거: [jax/_src/pjit.py · _cpp_pjit_cache_fun_only = make_jit_cpp_cache(8192), _get_fastpath_data](https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/jax/_src/pjit.py)
- 학습에 쓰는 법: 에피소드 길이·배치를 고정(패딩)하고 설정값은 static 으로 두어 캐시 적중을 유지한다.
- 함정: 가변 배치 크기·파이썬 스칼라 인자는 형태/static 값마다 재컴파일

