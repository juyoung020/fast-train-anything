# 고정 크기 요소 메모리 풀 (`object-memory-pool`)

- 분류: `memory-layout`
- 병목: `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [DLR-AMR/t8code](../../analyses/DLR-AMR__t8code.md)

- 근거: [src/t8_schemes/t8_standalone/t8_standalone_implementation.hxx · sc_mempool_new (element_size)](https://github.com/DLR-AMR/t8code/blob/4d2175a38868a7a75c6ec83460230e615d0ba47a/src/t8_schemes/t8_standalone/t8_standalone_implementation.hxx)
- 학습에 쓰는 법: 핫루프에서 개체 생성·삭제 시 malloc 대신 풀 재사용

