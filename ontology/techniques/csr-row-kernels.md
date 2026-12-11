# 희소행렬 CSC→CSR 전환 + 행(셀) 기준 커널 (`csr-row-kernels`)

- 분류: `memory-layout`
- 병목: `memory-bandwidth`, `uncoalesced-access`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [mberto79/XCALibre.jl](../../analyses/mberto79__XCALibre.jl.md)

- 근거: [docs/src/benchmarks.md · change of the sparse matrix storage format from CSC to CSR](https://github.com/mberto79/XCALibre.jl/blob/e22f1a32f6fcf8812041c7fd0b5d740a855e6c45/docs/src/benchmarks.md), [src/Multithread/spmvm.jl · CPU 다중 스레드 SpMV](https://github.com/mberto79/XCALibre.jl/blob/e22f1a32f6fcf8812041c7fd0b5d740a855e6c45/src/Multithread/spmvm.jl)
- 효과: claim: GPU 약 17배(v0.3.2 단일 코어 대비)의 주원인; source: docs/src/benchmarks.md; conditions: RTX 2060, 500k 셀
- 학습에 쓰는 법: 셀/개체당 스레드 1개가 자기 행만 쓰도록 행 지향 저장을 택해 원자 연산·흩어진 쓰기를 없앤다.

