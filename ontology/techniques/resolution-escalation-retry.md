# 솔버 수렴 실패 시 패널 수를 100→150→200 으로 올려 재시도 (`resolution-escalation-retry`)

- 분류: `convergence-control`
- 병목: `correctness-risk`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [UCBCFD/AirDbM](../../analyses/UCBCFD__AirDbM.md)

- 근거: [airfoilEval/airfoil_func_calls.m · panel_default = 100 / panel_step = 50 / while ((error_flag < 0) && (panel_level < 3) ...)](https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/airfoilEval/airfoil_func_calls.m)
- 학습에 쓰는 법: 기본은 싼 해상도로, 실패한 샘플만 해상도를 올려 재평가
- 함정: ? 루프 조건이 error_flag < 0 인데 성공(0)이면 panel_level 만 올라 3 도달 시 error_flag 77 로 덮일 수 있는 구조(추정; : 성공해도 세 번 다 돌고 실패 처리될 위험 — 코드 그대로 읽은 해석)

