# SciML/DiffEqGPU.jl (+ SciML/OrdinaryDiffEq.jl)

- 분야: Julia 범용 ODE 솔버의 GPU 앙상블 풀이. NVIDIA·AMD·Intel·Apple GPU
- 별표 목록에는 OrdinaryDiffEq.jl·DifferentialEquations.jl이 있고, GPU 경로가 DiffEqGPU.jl

## 속도 주장
- README에 수치 없음. GPUODEBenchmarks 저장소(C++/MPGOS, JAX, PyTorch 비교)만 링크
- 논문에 JAX/PyTorch 대비 20~100배 수치가 있다고 알려짐 (추정, 미확인)

## 핵심 교훈: `EnsembleGPUArray` vs `EnsembleGPUKernel` (`src/algorithms.jl`)
| | EnsembleGPUArray | EnsembleGPUKernel |
|---|---|---|
| 방식 | 모든 궤적의 u를 큰 행렬로 이어 붙이고 적분기 연산 하나하나를 배열 커널로 호출 | 풀이 전체를 GPU 커널 하나로 (`src/ensemblegpukernel/kernels.jl::ode_asolve_kernel`) |
| dt | "each group adapts together" — 배치 전체가 dt 공유 | 스레드마다 자기 integrator, `while integ.t < tspan[2]`로 궤적별 적응 |
| 오버헤드 | 연산마다 커널 launch | "minimizes kernel-launch overhead" |
| 단점 | 가장 어려운 궤적이 배치 전체 dt를 끌어내림 | f가 GPU 컴파일 가능해야 함, StaticArrays 필수, stiff는 해석적 Jacobian |
- 결론: **한 스텝(또는 풀이) 전체를 커널 하나에 넣는 메가커널이 기본**
- 고정 스텝 `ode_solve_kernel`과 적응 `ode_asolve_kernel` 분리, GPUArray에서는 `adaptive=false` 권장
- 커널 구현: `src/ensemblegpukernel/perform_step/gpu_tsit5_perform_step.jl` (vern7/9, rodas5P, kvaerno), 이벤트 감지 `test/callback_event_detection.jl`

## 주의할 점
- 기울기 경로는 커널 밖(SciMLSensitivity 몫, 추정)
