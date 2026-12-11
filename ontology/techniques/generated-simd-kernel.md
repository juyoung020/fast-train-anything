# xngen 템플릿(.c.in/.S.in) 에서 MR×NR·ld64/ld128·acc2/acc4 변형을 대량 생성, 벤치로 고름 (`generated-simd-kernel`)

- 분류: `codegen`
- 병목: `compute-bound`, `developer-time`, `instruction-throughput`
- 사용 저장소: 2개

다른 이름: @generated 로 변수 수별 손코딩 동등 SIMD(@turbo) 커널 생성 + 원시변수 사전계산 / xngen 템플릿(.c.in/.S.in) 에서 MR×NR·ld64/ld128·acc2/acc4 변형을 대량 생성, 벤치로 고름

## 사례

### [google/XNNPACK](../../analyses/google__XNNPACK.md)

- 근거: [src/f32-gemm/1x8-aarch64-neonfma-ld128-acc4.S.in · acc4 변형 템플릿](https://github.com/google/XNNPACK/blob/02219f6ad576c6f923871d1b9195f2c5fa006cac/src/f32-gemm/1x8-aarch64-neonfma-ld128-acc4.S.in), [tools/xngen.py · xngen](https://github.com/google/XNNPACK/blob/02219f6ad576c6f923871d1b9195f2c5fa006cac/tools/xngen.py)
- 학습에 쓰는 법: 타일·언롤·누산기 수 조합을 생성기로 만들어 장비별로 측정 선택

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- 근거: [src/solvers/dgsem_structured/dg_3d_turbo.jl · flux_differencing_kernel_turbo!](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dgsem_structured/dg_3d_turbo.jl), [src/auxiliary/mock_turbo.jl · macro turbo (LoopVectorization 없을 때 @simd 상당 대체)](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/auxiliary/mock_turbo.jl)
- 학습에 쓰는 법: 보존→원시 변환·로그 등 비싼 값은 노드별로 미리 계산해 쌍 루프에서 재사용, 변수 수별 전개 코드 자동 생성
- 함정: LoopVectorization 은 ForwardDiff Dual 미지원 → AD 시 폴백 경로

