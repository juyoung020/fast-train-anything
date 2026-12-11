# PI/PID 스텝 크기 제어(직전 오차 기억, 차수로 지수 스케일) (`pi-step-controller`)

- 분류: `convergence-control`
- 병목: `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [SciML/OrdinaryDiffEq.jl](../../analyses/SciML__OrdinaryDiffEq.jl.md)

- 근거: [lib/OrdinaryDiffEqCore/src/integrators/controllers.jl · PIController, PIDController, stepsize_controller!](https://github.com/SciML/OrdinaryDiffEq.jl/blob/fff26e8ae9f8e659f7bd40fe3898d585eac84afb/lib/OrdinaryDiffEqCore/src/integrators/controllers.jl)
- 학습에 쓰는 법: 적응 적분 시뮬에서 거부 스텝을 줄여 롤아웃 꼬리 지연을 줄인다
- 함정: 솔버별 beta1/beta2 기본값이 다르므로(DEFAULTBETA1S) 솔버 교체 시 같이 바꿔야

