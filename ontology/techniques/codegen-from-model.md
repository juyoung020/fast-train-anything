# 운동방정식(쿼터니언 기구학) 기호 유도 → CSE 생성 코드 (`codegen-from-model`)

- 분류: `codegen`
- 병목: `algorithmic-complexity`, `correctness-risk`, `developer-time`, `instruction-throughput`, `memory-capacity`, `python-overhead`, `register-pressure`, `wallclock-eval-cost`
- 사용 저장소: 17개

다른 이름: CasADi 기호 모델 → C(비용·기울기·제약) → Rust 솔버 크레이트 + Python/TCP 인터페이스 생성 / CasADi 로 동역학·비용 미분 C 코드 생성 + tera 템플릿으로 문제별 솔버·Makefile 생성 / CppADCodeGen으로 calc/calcDiff 를 C 소스 생성 후 GCC/Clang 동적 라이브러리로 컴파일 / Function 을 의존성 없는 C 코드로 생성(작업 배열 크기 고정, avoid_stack·casadi_real 타입 선택) / JAX 벡터장 → 스칼라 C + 야코비안, 계수표 단일 출처로 커널 생성 / JSBSim XML 기체 모델을 C 헤더(__constant__ double 표)로 생성해 CUDA 커널에 포함 / OpenAPI 명세에서 타입 코드 자동 생성 + 동기화 검사 / Simulink 모델에서 ArduPilot 커스텀 컨트롤러 코드 생성 / Simulink 모델을 Embedded Coder 공유 라이브러리(DLL)로 생성해 파이썬에서 호출 / SymPy 기호식 → CSE → numpy 함수 코드 생성 / TFLite 모델에서 층별 특화 C 코드(커널 크기·stride·채널 고정 함수) 생성 / YAML 사양(모델·적분기·발사체)에서 C++ API·파이썬 바인딩 생성 / torch 모듈의 계수표·상수를 읽어 CUDA 소스를 생성(숫자를 두 곳에 두지 않음), dtype 별 정확한 리터럴 / 기체 XML 설정을 OCaml 생성기로 C / 기호 운동방정식에서 C 코드 생성 + Cython 래퍼 컴파일(boundscheck/wraparound off) / 모델 행렬 모양별로 타일 상수(BM·BK)를 박은 LUT 커널 헤더와 설정 ini 를 생성 / 운동방정식(쿼터니언 기구학) 기호 유도 → CSE 생성 코드

## 사례

### [ECLIPSE-AI4Science/gradsolve](../../analyses/ECLIPSE-AI4Science__gradsolve.md)

- 근거: [gradsolve/cuda/_codegen.py · @TABLEAU@, @FIELD@ 치환](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/_codegen.py), [gradsolve/cuda/_scalar_ir.py · scalar IR](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/_scalar_ir.py), [gradsolve/cuda/_scalar_ad.py · scalar AD](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/_scalar_ad.py), [gradsolve/warp/jax_field.py · register_jax_field](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/warp/jax_field.py)
- 학습에 쓰는 법: 보상·동역학을 JAX 로 한 번 정의하고 거기서 CUDA 커널을 생성해 손 포팅 오류를 없앤다.

### [TensorAeroSpace/TensorAeroSpace](../../analyses/TensorAeroSpace__TensorAeroSpace.md)

- 근거: [tensoraerospace/aerospacemodel/simulinkModel/f16/f16_model_ert_shrlib_rtw/f16_model.c · f16_model_step](https://github.com/TensorAeroSpace/TensorAeroSpace/blob/c4def9bda8035ec6996ed1a92bf63e14f0f4954e/tensoraerospace/aerospacemodel/simulinkModel/f16/f16_model_ert_shrlib_rtw/f16_model.c), [tensoraerospace/aerospacemodel/utils/rtwtypes.py · rtwtypes](https://github.com/TensorAeroSpace/TensorAeroSpace/blob/c4def9bda8035ec6996ed1a92bf63e14f0f4954e/tensoraerospace/aerospacemodel/utils/rtwtypes.py)
- 학습에 쓰는 법: 기존 Simulink 기체 모델을 C 코드로 생성해 파이썬 환경의 스텝 함수로 재사용한다(재구현 비용 절감).
- 함정: win64 DLL 이 저장소에 커밋되어 플랫폼 종속. 추정: ctypes 호출 경계가 스텝마다 있어 배치화 불가

### [YudoTLE/openballistics](../../analyses/YudoTLE__openballistics.md)

- 근거: [codegen/__main__.py · main](https://github.com/YudoTLE/openballistics/blob/c317f62a964316e65a9bb1302e6a823d564c3cd5/codegen/__main__.py), [codegen/specs/integrators/rk45.yml · rk45 사양](https://github.com/YudoTLE/openballistics/blob/c317f62a964316e65a9bb1302e6a823d564c3cd5/codegen/specs/integrators/rk45.yml)
- 학습에 쓰는 법: 모델·적분기 조합이 많을 때 사양에서 템플릿 인스턴스와 바인딩을 생성해 손 코드 중복을 없앤다.

### [acados/acados](../../analyses/acados__acados.md)

- 근거: [interfaces/acados_template/acados_template/c_templates_tera · *.in.c 템플릿](https://github.com/acados/acados/blob/49c5186b6957ffa00096165b1d4e2763877d6324/interfaces/acados_template/acados_template/c_templates_tera)
- 학습에 쓰는 법: 모델별 고정 크기 C 코드를 생성해 MPC 를 학습 루프·임베디드에서 호출한다.
- 함정: check_code_reuse_possible: json 비교로 재생성·재빌드 생략 가능(배치 솔버 docstring)

### [alphaville/optimization-engine](../../analyses/alphaville__optimization-engine.md)

- 근거: [python/opengen/templates/icasadi/icasadi_lib.rs · icasadi template](https://github.com/alphaville/optimization-engine/blob/e243d0992ba0b091287199ed8b4d3bc9a63fcf35/python/opengen/templates/icasadi/icasadi_lib.rs), [python/opengen/templates/python/python_bindings.rs · PyO3 bindings template](https://github.com/alphaville/optimization-engine/blob/e243d0992ba0b091287199ed8b4d3bc9a63fcf35/python/opengen/templates/python/python_bindings.rs)
- 학습에 쓰는 법: 학습 루프 안에서 반복 호출되는 작은 최적화(안전 필터·MPC)를 파이썬에서 Rust 모듈로 생성해 호출.
- 함정: 파라미터는 런타임 입력이라 값이 바뀌어도 재컴파일 불필요(README).

### [casadi/casadi](../../analyses/casadi__casadi.md)

- 근거: [casadi/core/code_generator.cpp · CodeGenerator (avoid_stack, casadi_real, with_mem, unroll_args)](https://github.com/casadi/casadi/blob/5bc2c4b99eb5253c74c45b10a0943359143ab867/casadi/core/code_generator.cpp), [casadi/core/sx_function.cpp · SXFunction::codegen_body (g.reserve_work(worksize_))](https://github.com/casadi/casadi/blob/5bc2c4b99eb5253c74c45b10a0943359143ab867/casadi/core/sx_function.cpp)
- 학습에 쓰는 법: 기호 모델에서 C/CUDA 소스를 뽑아 손 포팅 없이 생성 커널로 쓴다(casadi_real 를 float 로).

### [gyuLee21/2026_AI_Pilot_Challenge-1st_Solution](../../analyses/gyuLee21__2026_AI_Pilot_Challenge-1st_Solution.md)

- 근거: [cuda_fdm/gen/gen_c_fdm.py · f16_gen.cuh 생성](https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/cuda_fdm/gen/gen_c_fdm.py)
- 학습에 쓰는 법: 비행 모델이 바뀌어도 생성기를 다시 돌려 GPU 시뮬을 손 포팅 없이 갱신.
- 함정: 생성 결과는 호스트 C 와 비교해 0 ft 일치 확인

### [iff-gsc/LADAC](../../analyses/iff-gsc__LADAC.md)

- 근거: [interfaces/ArduPilot_custom_controller · ArduPilot 코드 생성 인터페이스](https://github.com/iff-gsc/LADAC/blob/1a295a82ecdf70acfc296e959cc011cf12eedbf4/interfaces/ArduPilot_custom_controller)
- 학습에 쓰는 법: 시뮬에서 개발한 제어기를 코드 생성으로 실기 펌웨어에 옮겨 sim-to-real 이식 시간을 줄인다.

### [interuss/uas_standards](../../analyses/interuss__uas_standards.md)

- 근거: [Makefile · apis / lint (./tools/verify_sync.sh)](https://github.com/interuss/uas_standards/blob/15c05ba878efe76b7d47225fc7d673a9effb70f7/Makefile), [src/uas_standards/astm/f3411/v22a/api.py · # This file is autogenerated; do not modify manually!](https://github.com/interuss/uas_standards/blob/15c05ba878efe76b7d47225fc7d673a9effb70f7/src/uas_standards/astm/f3411/v22a/api.py)
- 학습에 쓰는 법: 관측·행동 스키마를 명세 하나에서 생성하고 CI 로 생성물 동기화 확인

### [juyoung020/jsbsim-f16-cuda](../../analyses/juyoung020__jsbsim-f16-cuda.md)

- 근거: [jsbsim_f16_cuda/fused_core.py · lit / arr / _aero_code / core_source](https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/jsbsim_f16_cuda/fused_core.py)
- 학습에 쓰는 법: 참조 구현(파이썬)의 테이블·상수를 단일 원천으로 두고 커널 소스를 생성해 포팅 오류와 이중 관리를 없앤다.
- 함정: float32 상수는 float32 로 반올림한 값을 9자리로 써야 torch 의 상수 하향 변환과 같아진다

```
def lit(x: float, dbl: bool) -> str:
    """float32 면 float32 로 반올림한 값을 9 자리로 (문자열 -> float 가 같은 값),
    float64 면 repr."""
```

### [loco-3d/crocoddyl](../../analyses/loco-3d__crocoddyl.md)

- 근거: [include/crocoddyl/core/codegen/action.hxx · ActionModelCodeGenTpl (ad_calc_, ad_calcDiff_, compileLib, GccCompiler/ClangCompiler)](https://github.com/loco-3d/crocoddyl/blob/4d12efc344344d2bcfc8a9ffdd67df4b1afea70d/include/crocoddyl/core/codegen/action.hxx)
- 학습에 쓰는 법: 보상·동역학 미분이 핫스팟이면 AD 테이프를 C로 떠서 컴파일한 함수로 대체.
- 함정: 모델 생성 시 컴파일 비용(compileLib). 파라미터는 np/updateParams 로 런타임에 넘겨 재컴파일을 피한다.

### [microsoft/BitNet](../../analyses/microsoft__BitNet.md)

- 근거: [utils/codegen_tl1.py · gen_tbl_impl](https://github.com/microsoft/BitNet/blob/0b341e582afbf9e1011f24744b554c96a3477eb5/utils/codegen_tl1.py), [preset_kernels/bitnet_b1_58-3B/kernel_config_tl1.ini · config](https://github.com/microsoft/BitNet/blob/0b341e582afbf9e1011f24744b554c96a3477eb5/preset_kernels/bitnet_b1_58-3B/kernel_config_tl1.ini)
- 학습에 쓰는 법: 고정 구조 정책망은 층 모양마다 상수 박은 커널을 생성

```
#define BM3200_8640 160
#define BBK3200_8640 64
inline void tbl_impl_3200_8640(int32_t* c, int8_t* lut, uint8_t* a) {
```

### [mit-han-lab/tinyengine](../../analyses/mit-han-lab__tinyengine.md)

- 근거: [code_generator/CodeGenerator.py · CodeGenerator](https://github.com/mit-han-lab/tinyengine/blob/47bb283ce9d7e33c6fea623b3792726046dc9cfa/code_generator/CodeGenerator.py), [code_generator/OpGenerator.py · OpGenerator](https://github.com/mit-han-lab/tinyengine/blob/47bb283ce9d7e33c6fea623b3792726046dc9cfa/code_generator/OpGenerator.py)
- 학습에 쓰는 법: 고정 정책 구조는 형상 상수를 박은 코드 생성으로 인터프리터 오버헤드 제거
- 함정: 특화 함수가 많아질수록 플래시(코드) 크기 증가 — profileResult 가 플래시도 함께 보고

### [nasa/simupy-flight](../../analyses/nasa__simupy-flight.md)

- 근거: [simupy_flight/kinematics.py · kinematics_state_function](https://github.com/nasa/simupy-flight/blob/70754e6916afc206e8c0abb386d1a9c98bf8f561/simupy_flight/kinematics.py), [derivation/direct_eom.ipynb · 유도 노트북](https://github.com/nasa/simupy-flight/blob/70754e6916afc206e8c0abb386d1a9c98bf8f561/derivation/direct_eom.ipynb)
- 학습에 쓰는 법: 비행 운동방정식을 손으로 옮기지 말고 기호 유도물에서 생성(CUDA 프린터로 바꾸면 커널 생성)
- 함정: 속도 0 이면 생성 코드가 0 으로 나눔(RuntimeWarning) — 호출 측에서 처리(README)

```
x5 = q_0**2; x6 = q_1**2; x7 = q_2**2; x8 = q_3**2
x9 = 1/(x5 + x6 + x7 + x8)
```

### [paparazzi/paparazzi](../../analyses/paparazzi__paparazzi.md)

- 근거: [sw/tools/generators/gen_airframe.ml · define_integer / define_out](https://github.com/paparazzi/paparazzi/blob/ce78ac50bb9aeddd46d1895672ca706d53cc5207/sw/tools/generators/gen_airframe.ml), [sw/tools/generators/gen_modules.ml · 모듈 주기 호출 코드 생성](https://github.com/paparazzi/paparazzi/blob/ce78ac50bb9aeddd46d1895672ca706d53cc5207/sw/tools/generators/gen_modules.ml)
- 학습에 쓰는 법: 환경 파라미터를 런타임 읽기 대신 생성 헤더의 컴파일 상수로 박아 상수 접기·분기 제거를 얻는다
- 함정: 단위 변환 실패 시 생성기가 exit 1(빌드 시점 검증)

### [pydy/pydy](../../analyses/pydy__pydy.md)

- 근거: [pydy/codegen/cython_code.py · CythonMatrixGenerator (pyx/setup.py 템플릿, @cython.boundscheck(False))](https://github.com/pydy/pydy/blob/401afb3ef036bb6ee778de51c2e3a2935512fe95/pydy/codegen/cython_code.py), [pydy/codegen/c_code.py · CMatrixGenerator](https://github.com/pydy/pydy/blob/401afb3ef036bb6ee778de51c2e3a2935512fe95/pydy/codegen/c_code.py), [pydy/codegen/ode_function_generators.py · CythonODEFunctionGenerator, LambdifyODEFunctionGenerator, SymjitODEFunctionGenerator](https://github.com/pydy/pydy/blob/401afb3ef036bb6ee778de51c2e3a2935512fe95/pydy/codegen/ode_function_generators.py)
- 학습에 쓰는 법: 로봇·다물체 환경 동역학을 기호로 유도한 뒤 C 코드로 내보내 스텝 함수를 파이썬 없이 돌린다(CUDA 생성으로도 같은 방식 확장 가능).
- 함정: 생성 C 함수는 C 연속 배열 요구 — solve_ivp 가 Fortran 배열을 주면 force_c_contiguous 로 복사(성능 손해, 주석)
- 함정: 링크 수가 늘면 기호 유도·컴파일 시간이 폭증(벤치가 derivation/codegen 시간을 따로 잼)

```
@cython.boundscheck(False)
@cython.wraparound(False)
def eval({python_args}):
    evaluate({c_args})
```

### [simupy/simupy](../../analyses/simupy__simupy.md)

- 근거: [simupy/codegen.py · process_funcs_to_print (sp.cse) / ModuleNumPyPrinter](https://github.com/simupy/simupy/blob/1c2c43af5d2363b8e85628a0681d2598ee00dd00/simupy/codegen.py), [simupy/systems/symbolic.py · DEFAULT_CODE_GENERATOR = lambdify_with_vector_args](https://github.com/simupy/simupy/blob/1c2c43af5d2363b8e85628a0681d2598ee00dd00/simupy/systems/symbolic.py)
- 학습에 쓰는 법: 운동방정식·보상 식을 기호로 정의하고 공통부분식 제거한 코드를 생성해 손 포팅 오류와 중복 계산 제거
- 함정: 생성 코드도 스칼라 파이썬 함수 — 호출당 파이썬 오버헤드는 남음(배치·jit 아님)

```
cse_out = sp.cse(funcs_to_print_dict['sym_expr'], order='none')
cse_subs = {k:v for k,v in cse_out[0]}
funcs_to_print_dict['extra_assignments'].update(cse_subs)
```

