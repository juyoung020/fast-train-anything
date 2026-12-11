# ImperialCollegeLondon/FENIAX

## 개요
JAX 비선형 고유 모달 공탄성 솔버. Nastran 선형 모델을 받아 기하 비선형·비행 동역학을 모드 좌표 ODE 로 풀고, 하중 케이스를 vmap+shard 로 GPU 동시 실행. 학습 관점: "파라미터만 다른 시뮬 수백 개를 한 번에" 의 실제 사례.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| 512 돌풍 케이스 38 초 | README.md | A100, FP64 |
| 256 정상 기동 케이스 14 초 | README.md | HW 미기재 |
| 300 모드·8 하중×11 증분 24 초 | README.md | A100 |
| Nastran 대비 100배 이상 | README.md | wingSP 자유 동역학 |

## 기법
1. **케이스 축 vmap** — `intrinsic/dynamicShard.py::main_20g21_3`: 입력 (rho, u, 돌풍 길이, 세기)마다 공력 행렬 스케일·돌풍 GAF·ODE 풀이까지 함수 하나, `jax.vmap`.
2. **디바이스 메시 분배** — `systems/intrinsicShard.py` `NamedSharding(mesh, P('x'))`, CPU는 `xla_force_host_platform_device_count`.
3. **scan RK4** — `systems/sollibs/runge_kutta.py::rk4`.
4. **고유 모달 ROM** — `intrinsic/dq_common.py` Γ1·Γ2 사전계산 2차 결합을 einsum으로.
5. **AD 민감도** — `dynamicAD.py`, FD 대조.

## 검증·측정
- Nastran sol 400 대조, AD vs FD, examples=CI. 벽시계+CPU 시간 로그. 벤치 설정 파일 2개.

## 반면교사
- 주석 처리된 jit 데코레이터 산재. FP64 기본.

## 출처
- https://github.com/ImperialCollegeLondon/FENIAX/blob/710b94981eb4e0101a35a6953b5c243219f16be4/README.md
- https://github.com/ImperialCollegeLondon/FENIAX/blob/710b94981eb4e0101a35a6953b5c243219f16be4/feniax/intrinsic/dynamicShard.py
- https://github.com/ImperialCollegeLondon/FENIAX/blob/710b94981eb4e0101a35a6953b5c243219f16be4/feniax/systems/intrinsicShard.py
- https://github.com/ImperialCollegeLondon/FENIAX/blob/710b94981eb4e0101a35a6953b5c243219f16be4/feniax/systems/sollibs/runge_kutta.py
- https://github.com/ImperialCollegeLondon/FENIAX/blob/710b94981eb4e0101a35a6953b5c243219f16be4/feniax/intrinsic/dq_common.py
