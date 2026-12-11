# 갱신 크기 기반 적응 Δt·파라미터 임베딩(성공 ×1.2, 실패 ×0.5), Newton 감쇠 1.0에서 ×1.2 성장 (`adaptive-step-continuation`)

- 분류: `warm-start-continuation`
- 병목: `ill-conditioning`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [WIAS-PDELib/VoronoiFVM.jl](../../analyses/WIAS-PDELib__VoronoiFVM.jl.md)

- 근거: [src/vfvm_solvercontrol.jl · Δt_grow 1.2, Δt_decrease 0.5, Δu_opt, damp_initial, damp_growth, handle_exceptions](https://github.com/WIAS-PDELib/VoronoiFVM.jl/blob/0e89c506fe5e16a9313599b26735a85ffc9e140e/src/vfvm_solvercontrol.jl)
- 학습에 쓰는 법: 어려운 정상상태는 파라미터를 0→1 로 임베딩하며 이전 해를 초기값으로(커리큘럼과 같은 구조).
- 함정: handle_exceptions=true 여야 Newton 실패 시 스텝을 줄여 재시도.

