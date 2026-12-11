# GCP 클러스터에서 물리 토폴로지(같은 블록·랙) 순서로 랭크 재배치해 이웃 랭크 통신을 가깝게 (`topology-aware-rank-order`)

- 분류: `multi-device`
- 병목: `communication`, `network-bandwidth`
- 사용 저장소: 1개

## 사례

### [allenai/OLMo-core](../../analyses/allenai__OLMo-core.md)

- 근거: [src/olmo_core/launch/reorder_ranks_in_gcp.py · main](https://github.com/allenai/OLMo-core/blob/2510b6347c09f4ee93790427deb6aeadf22566c8/src/olmo_core/launch/reorder_ranks_in_gcp.py)
- 학습에 쓰는 법: 다중 노드 링·파이프라인 통신에서 랭크 순서=물리 거리.
- 함정: 클라우드 메타데이터 서버 의존.

