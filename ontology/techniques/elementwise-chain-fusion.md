# 배열 연산 사슬을 하나의 GPU 셰이더(WGSL)로 융합, 리덕션·matmul 경계에서 끊기 (`elementwise-chain-fusion`)

- 분류: `kernel-fusion`
- 병목: `launch-overhead`, `memory-roundtrip`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [runmat-org/runmat](../../analyses/runmat-org__runmat.md)

- 근거: [crates/runmat-accelerate/src/fusion.rs · active_fusion, FusionKind](https://github.com/runmat-org/runmat/blob/6bd84db710142e9ed7d4a486fd7635925bc5d67f/crates/runmat-accelerate/src/fusion.rs), [crates/runmat-accelerate/src/fusion/wgsl_source.rs · (WGSL 생성)](https://github.com/runmat-org/runmat/blob/6bd84db710142e9ed7d4a486fd7635925bc5d67f/crates/runmat-accelerate/src/fusion/wgsl_source.rs), [crates/runmat-accelerate/src/fusion/matmul_boundary.rs · (matmul 경계)](https://github.com/runmat-org/runmat/blob/6bd84db710142e9ed7d4a486fd7635925bc5d67f/crates/runmat-accelerate/src/fusion/matmul_boundary.rs)
- 학습에 쓰는 법: 보상·관측 후처리의 원소별 연산 사슬을 한 커널로 묶어 중간 배열 왕복 제거
- 함정: 융합 허용(admission) 판정 비용 자체를 따로 관측해 커널 시간과 섞지 않음(admission.rs 주석)

