# @generated 로 변수 수별 손코딩 동등 SIMD(@turbo) 커널 생성 + 원시변수 사전계산 (`generated-simd-kernel`)

- 분류: `codegen`
- 병목: `compute-bound`, `instruction-throughput`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- 근거: [src/solvers/dgsem_structured/dg_3d_turbo.jl · flux_differencing_kernel_turbo!](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dgsem_structured/dg_3d_turbo.jl), [src/auxiliary/mock_turbo.jl · macro turbo (LoopVectorization 없을 때 @simd 상당 대체)](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/auxiliary/mock_turbo.jl)
- 학습에 쓰는 법: 보존→원시 변환·로그 등 비싼 값은 노드별로 미리 계산해 쌍 루프에서 재사용, 변수 수별 전개 코드 자동 생성
- 함정: LoopVectorization 은 ForwardDiff Dual 미지원 → AD 시 폴백 경로

