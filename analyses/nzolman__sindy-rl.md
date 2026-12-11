# nzolman/sindy-rl

## 개요
SINDy-RL 논문 코드. 비싼 환경(유체)에서 샘플 효율을 높이는 Dyna 구조 — 학습 고속화 중 "실제 시뮬 호출 줄이기" 계열의 대표 사례.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| 없음(샘플 효율 수치는 논문) | README.md | - |

## 기법
1. **Dyna + 희소 대리 환경** — `sindy_rl/dyna.py`, `env.py::BaseSurrogateEnv`, `dyn_fit_freq: 10`.
2. **bagging 앙상블 검증** — `dynamics.py::validate_ensemble` MSE 기준 안전 멤버, 중앙값/무작위 계수.
3. **버퍼에서 리셋** — `env.py::reset`.
4. **희소 정책 증류** — `sparse_policy/`.
5. **PBT** — `pbt_dyna.py`.

## 검증·측정
- 실험당 20 trial, 벤치 그림 스크립트.

## 반면교사
- 대리 모델 발산(1e6 상한으로 감지), ray 버전 고정.

## 출처
- https://github.com/nzolman/sindy-rl/blob/4b06a25f4175eb33c90f8c90a6c87dd14b81d8b4/sindy_rl/dyna.py
- https://github.com/nzolman/sindy-rl/blob/4b06a25f4175eb33c90f8c90a6c87dd14b81d8b4/sindy_rl/dynamics.py
- https://github.com/nzolman/sindy-rl/blob/4b06a25f4175eb33c90f8c90a6c87dd14b81d8b4/sindy_rl/env.py
