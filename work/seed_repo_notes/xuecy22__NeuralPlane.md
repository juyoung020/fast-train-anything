# xuecy22/NeuralPlane (NeurIPS 2024)

- 분야: 고정익 / PyTorch GPU 병렬 시뮬 + RL 벤치마크
- 라이선스: GPL-3.0, 별 77

## 무엇을 시뮬레이션하나
- JSBSim이 아니라 NASA hifi F-16(Stevens-Lewis 계열), C172P도 제공
- 공력 테이블 약 44개를 **작은 ReLU MLP로 근사** (`envs/models/F16/hifi_F16_AeroData.py`, `model/*.pth`)
- 엔진은 추력 명령 1차 필터만, FCS 없음, 대기 지수 근사, 평면 지구, Euler 각
- 적분 Euler, dt 0.02 s(50 Hz), `torchdiffeq.odeint_adjoint`
- 환경 4종: Control, Planning, SingleCombat(1:1), MultiCombat(n:n)

## 속도 주장
| 항목 | 값 |
|---|---|
| 원문 | 10^6기에서 한 스텝 0.2 s |
| 장비 | README에 없음 |
| 정밀도 | float32 |
| 측정 범위 | 환경 전체(env.step) |
| 환산 | 5 M 기·스텝/s(50 Hz) → 비행 시간 **0.1 M 기·초/s** |

## 속도를 낸 방법
- PyTorch 텐서 연산 eager 실행, float32
- 커널 융합·CUDA graph 없음

## 검증
- `test_model.py`가 MLP와 테이블 사이 R²만 확인, JSBSim 궤적 비교 없음

## 주의할 점 (측정 함정 사례)
- `envs/measure_env.py`가 `cuda.synchronize` 없이 시간을 잼 → GPU 비동기라 시간이 과소 측정될 수 있음
- 비교 대상 JSBSim 루프에 매 스텝 `print`가 있어 JSBSim이 불리
- 그래프 값은 저장된 .npy 재사용
