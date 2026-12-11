# 형상을 정하는 값은 StaticEnvParams(정적), 수치 값은 EnvParams(추적) 로 분리 (`static-args-recompile-guard`)

- 분류: `jit-compilation`
- 병목: `python-overhead`, `recompilation`
- 사용 저장소: 10개

다른 이름: @triton.jit(do_not_specialize=['T']) — 시퀀스 길이가 바뀌어도 재컴파일하지 않음, 옵션 기능은 heuristics 로 constexpr / C++ jit 캐시(8192) + static_argnums, 형태·dtype 고정 / JAX 컴포넌트의 compute 소스를 분석해 self 정적 속성을 자동 추출, jit 정적 인자로 넘겨 재추적 제어 / init_cache_length 등을 파이썬 int 대신 배열로 상태에 넣어 프롬프트 길이마다 재컴파일 방지 / requires_grad 를 바꾸는 대신 bias 를 detach 하는 인자, 96판은 학습/고정 두 컴파일 모델을 두고 state_dict 로 전환 / static 인자·캐시로 재컴파일 방지 / 모든 API 함수를 명시 input_signature + autograph=False tf.function 으로 감싸 재추적 방지 / 모양·dtype·정적 인자 값으로 그래프 캐시 / 사용자 입력의 weak_type 을 벗겨 jit 재컴파일 방지 / 형상을 정하는 값은 StaticEnvParams(정적), 수치 값은 EnvParams(추적) 로 분리

## 사례

### [KellerJordan/cifar10-airbench](../../analyses/KellerJordan__cifar10-airbench.md)

- 근거: [airbench94_muon.py · CifarNet.forward](https://github.com/KellerJordan/cifar10-airbench/blob/4c1b6d1e3889b037efadcfd5c0ea65b246592362/airbench94_muon.py), [airbench96_faster.py · main (model_trainbias / model_freezebias)](https://github.com/KellerJordan/cifar10-airbench/blob/4c1b6d1e3889b037efadcfd5c0ea65b246592362/airbench96_faster.py)
- 학습에 쓰는 법: 학습 도중 일부 파라미터를 얼릴 때 그래프 재컴파일을 피한다.

```
x = F.conv2d(x, self.whiten.weight, b if whiten_bias_grad else b.detach())
```

### [MichaelTMatthews/Craftax](../../analyses/MichaelTMatthews__Craftax.md)

- 근거: [craftax/craftax/envs/craftax_symbolic_env.py · default_static_params / default_params, craftax_step(rng, state, action, params, self.static_env_params)](https://github.com/MichaelTMatthews/Craftax/blob/d8499d3da008f21c8b67404aae72551c9b1d636a/craftax/craftax/envs/craftax_symbolic_env.py)
- 학습에 쓰는 법: 지도 크기·개체 상한은 정적, 보상 계수 등은 추적 인자로 두어 vmap·재컴파일 회피
- 함정: README - 첫 렌더 컴파일 약 30초, 첫 행동 약 20초

```
state, reward = craftax_step(rng, state, action, params, self.static_env_params)
```

### [OpenMDAO/OpenMDAO](../../analyses/OpenMDAO__OpenMDAO.md)

- 근거: [openmdao/utils/jax_utils.py · get_self_static_attrs / _get_self_statics_func / _static_ops = {'reshape'}](https://github.com/OpenMDAO/OpenMDAO/blob/3cd7292f29081a26a671665c567658deaf98a5ed/openmdao/utils/jax_utils.py), [openmdao/components/jax_explicit_comp.py · JaxExplicitComponent](https://github.com/OpenMDAO/OpenMDAO/blob/3cd7292f29081a26a671665c567658deaf98a5ed/openmdao/components/jax_explicit_comp.py)
- 학습에 쓰는 법: 환경 클래스 설정값을 자동으로 static 으로 분리해 jit 재컴파일 원인을 줄이는 패턴.
- 함정: 정적 속성이 바뀌면 재컴파일 — 정적 속성 튜플이 jit 캐시 키.
- 함정: reshape 같은 연산은 정적 인자가 필요해 np 로 남겨야 한다(jnp 변환 제외).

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

### [fla-org/flash-linear-attention](../../analyses/fla-org__flash-linear-attention.md)

- 근거: [fla/ops/common/chunk_h.py · @triton.jit(do_not_specialize=['T']) / @triton.heuristics(USE_INITIAL_STATE, STORE_FINAL_STATE)](https://github.com/fla-org/flash-linear-attention/blob/761f54ea5d590c6295c4eed0385bdece666cbf89/fla/ops/common/chunk_h.py)
- 학습에 쓰는 법: 학습 중 변하는 길이·배치 인자는 특수화에서 빼고, 기능 플래그만 constexpr
- 함정: Triton 은 정수 인자가 1 이거나 16 배수면 기본 특수화 → 가변 길이 인자는 do_not_specialize 필수

```
@triton.heuristics({'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
                    'STORE_FINAL_STATE': lambda args: args['ht'] is not None})
@triton.jit(do_not_specialize=['T'])
```

### [google-deepmind/gemma](../../analyses/google-deepmind__gemma.md)

- 근거: [gemma/gm/text/_sampler_loop.py · SamplingState.init_cache_length (Int array), _sample_loop jax.jit static_argnames=self](https://github.com/google-deepmind/gemma/blob/19e2a13999ba10b818ee128dfe33a8d50afa1684/gemma/gm/text/_sampler_loop.py)
- 학습에 쓰는 법: 가변 길이 롤아웃 생성기

```
# Are converted to array to avoid re-compilation when `init_cache_length`
```

### [google/brax](../../analyses/google__brax.md)

- 근거: [brax/training/agents/ppo/train.py · _strip_weak_type](https://github.com/google/brax/blob/e92ec419b7c03679733dd6d4f0a62ce9caa41125/brax/training/agents/ppo/train.py)
- 학습에 쓰는 법: jit 함수 경계에 들어가는 pytree 의 dtype·weak_type 을 고정
- 함정: 파이썬 float 와 jnp 스칼라가 섞이면 weak_type 차이로 같은 형상에서도 재컴파일

```
# avoid extra jit recompilations we strip all weak types from user input
leaf = jnp.asarray(leaf); return jnp.astype(leaf, leaf.dtype)
```

### [jax-ml/jax](../../analyses/jax-ml__jax.md)

- 근거: [jax/_src/pjit.py · _cpp_pjit_cache_fun_only = make_jit_cpp_cache(8192), _get_fastpath_data](https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/jax/_src/pjit.py)
- 학습에 쓰는 법: 에피소드 길이·배치를 고정(패딩)하고 설정값은 static 으로 두어 캐시 적중을 유지한다.
- 함정: 가변 배치 크기·파이썬 스칼라 인자는 형태/static 값마다 재컴파일

### [tensorforce/tensorforce](../../analyses/tensorforce__tensorforce.md)

- 근거: [tensorforce/core/module.py · tf_function (function_graphs[str(graph_params)] = tf.function(..., input_signature=..., autograph=False))](https://github.com/tensorforce/tensorforce/blob/b05defa283d8054d3165740c74c6604aa38c81d4/tensorforce/core/module.py), [tensorforce/core/models/model.py · @tf_function(num_args=...) act/observe/independent_act](https://github.com/tensorforce/tensorforce/blob/b05defa283d8054d3165740c74c6604aa38c81d4/tensorforce/core/models/model.py)
- 학습에 쓰는 법: act/update 를 고정 시그니처 그래프로 컴파일해 배치 크기·형상 변화로 인한 재추적을 막는다.
- 함정: 그래프 파라미터 조합마다 그래프를 사전에 따로 캐시(str 키)

```
function_graphs[str(graph_params)] = tf.function(
    input_signature=input_signature.to_list(to_dict=dict_interface),
    autograph=False)
```

