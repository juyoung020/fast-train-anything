# @tensor_cache 로 같은 cu_seqlens 에 대한 청크 인덱스·오프셋 전처리 결과를 재사용(레이어마다 재계산 안 함) (`preprocessing-result-cache`)

- 분류: `preprocessing-reduction`
- 병목: `host-sync`, `launch-overhead`, `preprocessing-cost`
- 사용 저장소: 1개

## 사례

### [fla-org/flash-linear-attention](../../analyses/fla-org__flash-linear-attention.md)

- 근거: [fla/ops/utils/index.py · @tensor_cache prepare_chunk_offsets](https://github.com/fla-org/flash-linear-attention/blob/761f54ea5d590c6295c4eed0385bdece666cbf89/fla/ops/utils/index.py)
- 학습에 쓰는 법: 배치 메타데이터(경계·인덱스)는 스텝당 한 번 만들고 모든 레이어가 공유
- 함정: 캐시 키가 텐서 동일성 기반 — 내용이 같아도 새 텐서면 재계산(추정:)

