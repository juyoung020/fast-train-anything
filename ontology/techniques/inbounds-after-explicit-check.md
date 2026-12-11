# 루프 밖에서 한 번 축 검사 후 @inbounds 전파(전역 bounds-check 끄기 금지) (`inbounds-after-explicit-check`)

- 분류: `divergence`
- 병목: `instruction-throughput`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- 근거: [src/solvers/dgsem_p4est/dg_3d.jl · prolong2interfaces! (@boundscheck check_axes … @inbounds)](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dgsem_p4est/dg_3d.jl), [docs/src/performance.md · Do not disable bounds checking globally](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/docs/src/performance.md)
- 학습에 쓰는 법: 커널 진입 시 크기를 한 번 검증하고 내부는 무검사 — 안전성과 속도 양립
- 함정: --check-bounds=no 는 Julia 1.13 이전에서 오히려 크게 느려짐(문서)

