# LSDOlab/lsdo_geo 분석

## 개요
LSDO Lab의 형상 모델링·매개화(B-스플라인, FFD, 단면 매개화, 조립체) 패키지. CSDL 그래프로 미분 가능. relevance: partial.

## 속도 주장
없음.

## 기법
- **상수 KKT 사전 역행렬 (constant-kkt-prefactor)**: `ParameterizationSolver(constant_kkt=True)` → `setup_constant_kkt`에서 KKT 조립·`np.linalg.inv`(실패 시 pinv), 평가마다 `csdl.matvec` 1회.
- **정확 헤시안 주입 (exact-hessian-injection-qp)**: 이차 목적+선형 제약이면 헤시안 2W 주입 → AD 스윕 생략, 뉴턴 1회.
- **덩어리 브로드캐스트 (chunked-broadcast-geometry-queries)**: `signed_distance.py` 입체각·와인딩 넘버를 5e5/1e6 원소 기준 덩어리로.
- **mellowmax 벌칙**: 부등식 제약의 매끄러운 활성화.

## 반면교사
- 명시 역행렬, 공간 자료구조 없는 전수 거리 계산.

## 출처
- https://github.com/LSDOlab/lsdo_geo/blob/a52d21599ddf41c970a4df10caaa28ed4f27bd85/lsdo_geo/core/parameterization/parameterization_solver.py
- https://github.com/LSDOlab/lsdo_geo/blob/a52d21599ddf41c970a4df10caaa28ed4f27bd85/lsdo_geo/core/geometry/signed_distance.py
- https://github.com/LSDOlab/lsdo_geo/blob/a52d21599ddf41c970a4df10caaa28ed4f27bd85/lsdo_geo/optimization/optimization.py
