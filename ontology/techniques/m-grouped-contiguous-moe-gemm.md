# MoE 전문가 GEMM 을 M 축만 그룹화(N·K 고정), 토큰을 블록 크기 정렬로 이어 붙인 contiguous/masked 레이아웃 (`m-grouped-contiguous-moe-gemm`)

- 분류: `scheduling-batching`
- 병목: `launch-overhead`, `load-imbalance`
- 사용 저장소: 1개

## 사례

### [deepseek-ai/DeepGEMM](../../analyses/deepseek-ai__DeepGEMM.md)

- 근거: [README.md · Grouped GEMMs (contiguous layout)](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/README.md)
- 학습에 쓰는 법: 여러 작은 정책(앙상블·멀티태스크 헤드)을 같은 N·K 로 묶어 한 커널로
- 함정: 각 전문가 구간은 M 블록 크기로 정렬해야 함(get_mk_alignment_for_contiguous_layout)

