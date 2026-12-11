# 스레드별 작업 버퍼 사전 할당(maxthreadid 개) (`per-thread-scratch-buffers`)

- 분류: `memory-layout`
- 병목: `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- 근거: [src/solvers/dgsem_tree/dg_2d.jl · create_f_threaded / create_cache_mortar (MArray per thread)](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dgsem_tree/dg_2d.jl)
- 학습에 쓰는 법: 병렬 루프 안 임시 배열 할당 제거

