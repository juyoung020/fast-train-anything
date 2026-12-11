# jax.checkpoint 정책으로 저장/재계산/CPU 오프로드 선택 (`remat-policy`)

- 분류: `memory-saving`
- 병목: `activation-memory`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [jax-ml/jax](../../analyses/jax-ml__jax.md)

- 근거: [jax/_src/ad_checkpoint.py · checkpoint_policies (dots_with_no_batch_dims_saveable, save_only_these_names, offload_dot_with_no_batch_dims)](https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/jax/_src/ad_checkpoint.py), [docs/gradient-checkpointing.md · Custom policies for offload](https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/docs/gradient-checkpointing.md)
- 학습에 쓰는 법: 긴 BPTT·미분 가능 시뮬 롤아웃의 활성 메모리를 정책 한 줄로 조절해 배치를 키운다.
- 함정: 재계산은 FLOP 을 늘린다 — FLOP-bound 인 matmul 결과는 저장하고 싼 원소별 연산은 재계산이 기본 권장

