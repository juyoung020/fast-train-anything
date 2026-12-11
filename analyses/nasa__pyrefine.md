# nasa/pyrefine 분석

## 개요
refine(메트릭 기반 메시 적응) + FUN3D/SFE를 PBS 클러스터 작업으로 반복하는 구동기. 사이클 = 유동 해석 → 다음 복잡도 계산 → 조기 종료 판정 → refine. relevance: partial.

## 속도 주장
없음.

## 기법
- **복잡도 연속법 일정** (`controller/smooth_transition.py`): 5단계 고정 + 4단계 전이로 2배. 충격파 이동에 따른 솔버 불안정 완화.
- **출력 수렴 기반 단계 전환** (`controller/monitor_quantity.py`): 직전 2단계 대비 상대 오차 < 1 %면 복잡도 2배, 최대 20단계.
- **문제 크기 비례 자원 요청** (`adaptation_driver.py` `_set_node_request_size`).
- **수반 기반 목표 지향 적응** (`refine/goal_oriented.py`, `simulation/fun3d_adjoint.py`).
- multiscale은 `refmpi loop current next complexity --norm-power p --interpolant mach`.

## 검증
- pytest, GitLab CI.

## 출처
- https://github.com/nasa/pyrefine/blob/ce7e404b311c0a85fe68fa0bc2c183906f500492/pyrefine/controller/smooth_transition.py
- https://github.com/nasa/pyrefine/blob/ce7e404b311c0a85fe68fa0bc2c183906f500492/pyrefine/controller/monitor_quantity.py
- https://github.com/nasa/pyrefine/blob/ce7e404b311c0a85fe68fa0bc2c183906f500492/pyrefine/adaptation_driver.py
- https://github.com/nasa/pyrefine/blob/ce7e404b311c0a85fe68fa0bc2c183906f500492/pyrefine/refine/multiscale.py
