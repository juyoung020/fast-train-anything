# xuecy22/NeuralPlane 분석

- 커밋 29e67605c5338d5170a3a927c47d18c125a02590 / 별 77 / GPL-3.0 / relevance: core

## 개요
NeurIPS 2024 고정익 RL 벤치. NASA hifi F-16(Stevens-Lewis 계열) 공력 테이블을 MLP 로 근사, PyTorch eager 텐서로 기체 배치를 적분(torchdiffeq, dt 0.02 s). 환경: Control/Planning/SingleCombat/MultiCombat.

## 속도 주장
| 원문 | 장비 | 정밀도 | 범위 | 환산 |
|---|---|---|---|---|
| 10^6 기체 한 스텝 0.2 s | 미기재 | fp32 | env.step | 5 M 기·스텝/s → 0.1 M 기·초/s |

## 기법
1. **테이블→MLP 대리모델** (`hifi_F16_AeroData.py`): Cx·Cz·Cm·Cy·Cn·Cl·Cxq… 각각 MLP(.pth).
2. **텐서 배치 적분** (`F16_model.py` `update`, `F16_dynamics.py` `nlplant`).
3. **1차 액추에이터 필터**(0.9/0.1 고정).

## 반면교사
- `measure_env.py`: synchronize 없는 time.time(), JSBSim 루프 print.
- 매 스텝 `torch.tensor([0., dt], device=...)` 생성, hstack 연쇄, 롤아웃에 `odeint_adjoint`.
- 필터 계수가 dt 와 무관.
- 검증이 R² 만 — 궤적 대조 없음.

## 학습에 쓰는 법
테이블 MLP 화는 GPU 친화적이지만 궤적 대조(reference-parity) 필수. 측정은 synchronize + warmup. 상수 텐서는 미리 장치에 만들어 둠.

## 출처
- https://github.com/xuecy22/NeuralPlane/blob/29e67605c5338d5170a3a927c47d18c125a02590/README.md
- https://github.com/xuecy22/NeuralPlane/blob/29e67605c5338d5170a3a927c47d18c125a02590/envs/measure_env.py
- https://github.com/xuecy22/NeuralPlane/blob/29e67605c5338d5170a3a927c47d18c125a02590/envs/models/F16_model.py
- https://github.com/xuecy22/NeuralPlane/blob/29e67605c5338d5170a3a927c47d18c125a02590/envs/models/F16/hifi_F16_AeroData.py
- https://github.com/xuecy22/NeuralPlane/blob/29e67605c5338d5170a3a927c47d18c125a02590/envs/models/F16/model/test_model.py
