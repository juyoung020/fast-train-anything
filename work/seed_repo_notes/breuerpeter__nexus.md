# breuerpeter/nexus

- 분야: 비행 스택(PX4 SITL) 시뮬레이션 / Newton(Warp) 기반, CUDA Graph

## 속도 주장
| 출처 | 조건 | 값 |
|---|---|---|
| CI 기록 `docs/data/examples_bench.json` | A10G, PID 루프 | 실시간 배율(RTF) 6.24× |
| `docs/design/execution.md` | RTX 5080, PID 단일 그래프 | 약 19× (예전 CPU 기본 약 1.0×) |
| 같은 문서 | acados(호스트) 포함 | 0.7× → 1.4× |
| 같은 문서 | 학습된 정책 | 0.5× → 4.8× |

- PX4 lockstep 폐루프 측정이라 물리만의 처리량이 아님. 물리 하위 스텝 주파수 미확인 → 스텝/s 환산 불가

## 속도를 낸 방법
- **틱 전체를 CUDA Graph로 캡처하고 호스트 단계에서만 자르기** (`docs/design/execution.md` §Stages, Capture)
  - 예: `graph(clock→esc×4→propeller×4→step→imu…) host(truth) graph(record)`
  - 캡처 그래프는 같은 버퍼를 재사용 → 센서 노이즈 시드는 그래프 안 장치 스텝 카운터로 바꿔야 함 (안 그러면 PX4가 "멈춘 센서"로 판단)
  - 캡처 전에 버퍼 전부 할당
- **고장 주입 단계는 필요할 때만 그래프에 붙임** (`ARCHITECTURE.md:70`): 첫 고장 때 해당 세그먼트만 재캡처, 주입 없으면 비용 0
- **같은 커널을 미분(Warp tape)과 그래프 캡처에 공용** (`execution.md` §"Capture and AD share one prerequisite"): 둘 다 호스트 경계를 넘지 않는 것이 전제

## 검증·측정 위생
- **결정론 정책** (`execution.md` §Determinism): mujoco-warp의 float atomic 때문에 CPU 단일 스레드를 비트 동일 기준으로, CI에서 두 번 돌려 비교. GPU는 허용오차 게이트
- 처음 250 제어 스텝 제외하고 steady RTF만 측정, 1000틱 창 단위 분산 기록
- A10G 고정 하드웨어 기준값(`scripts/ci/examples_baselines.json`)으로 CI 성능 회귀 차단

## 모델
- 모터(KV·저항·전류 한계), 프로펠러 H-force 모델
