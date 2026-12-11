# meco-group/impact

## 개요
NMPC 툴체인(Florez et al., IFAC 2023). rockit 위에 MPC 명세 API, YAML 모델 로더, 그리고 "생성물(artifact)" 내보내기: CasADi C 코드 + 래퍼 C API + Simulink S-function + ROS 2 패키지 + CMake. 성능 기법은 대부분 코드 생성·빌드·웜스타트 API 쪽이다.

## 속도 주장
없음.

## 기법
| id | 위치 | 요지 |
|---|---|---|
| model-codegen-compiled-solver | `impact/mpc.py` `MPC.export` | OCP 함수(`ocpfun`) 전체를 `CodeGenerator` 로 C 생성. 안 되면 `.casadi` 직렬화로 폴백 |
| build-mode-optimization-flags | 같은 곳 | `standard=-O1`(기본!), `release=-O3`, `release_native=-O3 -march=native` |
| common-subexpression-elimination-model | `MPC.add_model` | `casadi.cse` 로 ode/alg/출력 동시 CSE |
| hotstart-coldstart-freshstart-api | 생성 C 템플릿 | 직전 해 복사 / 쌍대 리셋 / 명목 궤적 |
| inject-solver-runtime-stats | `MPC.patch_codegen` | 생성 코드에 `clock()` 기반 runtime 통계, QP 실패 시 `return -100` |

```python
cg = CodeGenerator(name+"_codegen", options)
cg.add(ocpfun); cg.generate(build_dir_abs+os.sep)
```

## 함정
- `hotstart_symbol = lam_g` 다음 줄에서 `MX(0,1)` 로 덮어씀 → 쌍대 웜스타트 실제로 없음. hotstart 는 시프트 없이 복사.
- 기본 빌드 모드 -O1.
- `clock()` 는 CPU 시간.

## 학습에 쓰는 법
MPC 전문가를 RL 롤아웃·모방학습 데이터 생성에 쓸 때 생성 C 라이브러리 + release 빌드 + hotstart 를 쓰고, 반환된 runtime/상태로 실패 샘플을 거른다.

## 출처
- https://github.com/meco-group/impact/blob/f658034303766f73b92fe3517a38b0f7e50bb945/impact/mpc.py
- https://github.com/meco-group/impact/blob/f658034303766f73b92fe3517a38b0f7e50bb945/README.md
