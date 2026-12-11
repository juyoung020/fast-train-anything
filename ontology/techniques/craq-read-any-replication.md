# 체인 복제(CRAQ) — 쓰기는 머리에서 꼬리로, 읽기는 체인의 모든 복제본에 분산해 읽기 대역을 복제 수만큼 쓴다 (`craq-read-any-replication`)

- 분류: `data-pipeline`
- 병목: `load-imbalance`, `network-bandwidth`
- 사용 저장소: 1개

## 사례

### [deepseek-ai/3FS](../../analyses/deepseek-ai__3FS.md)

- 근거: [docs/design_notes.md · Data replication](https://github.com/deepseek-ai/3FS/blob/e23f2af4a0c39a4270888737a35a7327a5e59a5d/docs/design_notes.md), [src/storage/service/ReliableForwarding.cc · ReliableForwarding](https://github.com/deepseek-ai/3FS/blob/e23f2af4a0c39a4270888737a35a7327a5e59a5d/src/storage/service/ReliableForwarding.cc)
- 학습에 쓰는 법: 읽기 위주(학습 데이터·체크포인트 로드)는 모든 복제본을 읽기에 쓰도록 배치.
- 함정: pending 버전이 있으면 특수 상태를 돌려주고 클라이언트가 재시도 또는 relaxed read — 꼬리에 버전 질의하지 않음.

