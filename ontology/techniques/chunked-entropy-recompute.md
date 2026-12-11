# 로짓 엔트로피를 [chunk, vocab] 단위로 계산하고 학습 중엔 엔트로피만 재계산 체크포인트 (`chunked-entropy-recompute`)

- 분류: `memory-saving`
- 병목: `activation-memory`
- 사용 저장소: 1개

## 사례

### [verl-project/verl](../../analyses/verl-project__verl.md)

- 근거: [docs/perf/perf_tuning.rst · Memory optimization for entropy calculation from logits](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/docs/perf/perf_tuning.rst)
- 학습에 쓰는 법: 엔트로피 보너스·모니터링이 있는 RL 에서 로짓 크기 피크를 청크 크기로 묶는다
- 함정: 전체 계산 시 메모리 ≈ [bsz*seq, vocab] × (4+2+1) 바이트
- 함정: 일반 그래디언트 체크포인트는 엔트로피 계산에 적용되지 않음 → entropy_checkpointing 따로

