# byuflowlab/CCBlade.jl

commit `2a3838d10703d805d5b864de95165a57a09b6bbb` · Julia · relevance: core

## 개요
프로펠러·풍력 터빈 BEM 해석. 핵심은 수렴이 보장되는 1변수 정식화(Ning 2014)와 미분 친화적 설계.

## 속도 주장
없음(README: "provably convergent", "Compatible with AD tools like ForwardDiff").

## 기법
1. **1변수 잔차 + 괄호 Brent (scalar-residual-bracketed-root, 새 기법)** — `src/CCBlade.jl` `solve`: 유입각 φ에 대한 잔차, 사분면(q1~q4) 순서로 `firstbracket(npts=10)` 부호 변화 탐색 → `FLOWMath.brent`. 괄호 실패 시 경고 + 0 하중.
2. **ImplicitAD (implicit-function-ad, 새 기법)** — `phistar = implicit(solve, residual, xv, pv)`: AD가 Brent 반복을 추적하지 않고 수렴해에서 음함수 정리로 도함수.
3. **탐색 방향 휴리스틱 (search-direction-heuristic, 새 기법)** — Vx·Vy 부호로 사분면 순서·후진 탐색 결정.
4. 섹션 배열은 broadcasting 으로 호출(`solve.(Ref(rotor), sections, ops)`), `Base.similar` 를 구조체에 정의해 broadcast 결과 배열 생성.

## 학습에 쓰는 법
드론 환경 프롭 모델을 수렴 보장 근찾기로(배치 시 반복 수 상한·분기 감소), 미분 가능 시뮬에서 반복 풀이는 음함수 정리로 미분.

## 출처
- https://github.com/byuflowlab/CCBlade.jl/blob/2a3838d10703d805d5b864de95165a57a09b6bbb/src/CCBlade.jl
- https://github.com/byuflowlab/CCBlade.jl/blob/2a3838d10703d805d5b864de95165a57a09b6bbb/README.md
