# 선형 재귀 x[k+1]=A x[k]+B u[k] 에서 B·u 전체를 GEMM 한 번으로 먼저 계산 (`batched-input-gemm-recurrence`)

- 분류: `linear-algebra`
- 병목: `launch-overhead`, `memory-roundtrip`
- 사용 저장소: 1개

## 사례

### [JuliaControl/ControlSystems.jl](../../analyses/JuliaControl__ControlSystems.jl.md)

- 근거: [lib/ControlSystemsBase/src/timeresp.jl · ltitr!](https://github.com/JuliaControl/ControlSystems.jl/blob/ed87b31bf2e7cccdf66f6ba2054e574ccc0405a8/lib/ControlSystemsBase/src/timeresp.jl)
- 학습에 쓰는 법: 개방루프 입력이 정해진 선형 모델 롤아웃(대리모델·MPC 예측)은 입력항을 한 번의 행렬곱으로, 상태 재귀만 순차로.
- 함정: 입력이 상태 피드백 함수 u(x,t) 면 미리 묶을 수 없음(별도 경로)

```
mul!(x[:, 2:end], B, u[:, 1:end-1]) # Do all multiplications B*u[:,k] to save view allocations
for k=1:n-1
    mul!(x[:, k+1], A, x[:,k], true, true)
end
```

