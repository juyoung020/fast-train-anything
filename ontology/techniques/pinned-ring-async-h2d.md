# 페이지 고정 호스트 슬롯 16개 링 + 슬롯별 이벤트로 배치 H2D를 진짜 비동기 DMA로 (`pinned-ring-async-h2d`)

- 분류: `data-pipeline`
- 병목: `dataloader-stall`, `host-sync`, `pcie-transfer`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [KellerJordan/modded-nanogpt](../../analyses/KellerJordan__modded-nanogpt.md)

- 근거: [track_1_short/perf/pinned_batches.py · PinnedSlot / PINNED_BATCH_SLOTS](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/perf/pinned_batches.py)
- 학습에 쓰는 법: 그래프로 호스트가 앞서 달릴 때 남는 호스트 정지는 곧 스텝 시간 — 입력은 핀 링으로.
- 함정: pageable 텐서의 non_blocking=True 는 드라이버 스테이징 때문에 호스트가 막힌다.

