# JuliaControl/ControlSystemIdentification.jl

## 개요
ControlSystems.jl 호환 시스템 식별 툴박스. ARX(최소제곱·TLS), PLR, N4SID·PBSID 부분공간, PEM(예측오차법), LPV, 주파수응답 추정. 학습 고속화와는 "데이터로 동역학 모델을 빨리·안정적으로 맞추는 수학" 측면에서 연결. relevance: partial.

## 속도 주장
없음.

## 기법
1. **부분공간 웜스타트** (subspace-warm-start-pem, 신규) — `newpem` 기본 초기값 `sys0 = subspaceid(...)`.
2. **삼중대각 A 파라미터화** (tridiagonal-state-parametrization, 신규) — `trivec(A)`; 비식별 방향은 공분산 계산 시 제거.
3. **칼만 예측오차 PEM** (pem-kalman-residual-sysid) — `predloss` 에 불안정 벌점 `min(10*c1*unstab,1e6)`, 다출력 ML 재가중(`ml_reweight`).
4. **ForwardDiff 기울기** (forwarddiff-dual-gradient, 신규) — `autodiff=AutoForwardDiff()` 기본, `AutoFiniteDiff()` 대안.

## 검증
- `test/` 기능별 시험: 알려진 시스템으로 데이터 생성 후 식별 결과 비교.

## 반면교사
- `subspace.jl` `proj(A,B) = (svd!(B*B') \ (A*B')')'` — 주석에 "QR 로 개선 가능" 명시. 정규방정식은 조건수를 제곱한다.

## 출처
- https://github.com/JuliaControl/ControlSystemIdentification.jl/blob/6599aeb667e95cea335dbc2067ed54c1fd220b83/src/pem.jl
- https://github.com/JuliaControl/ControlSystemIdentification.jl/blob/6599aeb667e95cea335dbc2067ed54c1fd220b83/src/subspace.jl
- https://github.com/JuliaControl/ControlSystemIdentification.jl/blob/6599aeb667e95cea335dbc2067ed54c1fd220b83/src/arx.jl
