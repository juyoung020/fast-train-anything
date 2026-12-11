# 페이지 토큰 단위 배치 수집 + 배치 내 중복 제거 후 일괄 쓰기 (`batched-paged-ingestion`)

- 분류: `data-pipeline`
- 병목: `serialization`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [DLR-SC/VESA2](../../analyses/DLR-SC__VESA2.md)

- 근거: [BACKEND/src/ingestion/SyncOrchestrator.ts · batchSize = 100, interBatchSleepMs = 1000, fetchPage](https://github.com/DLR-SC/VESA2/blob/976d12f80317cf1ef68a32cbaa8d681f99ca5536/BACKEND/src/ingestion/SyncOrchestrator.ts), [BACKEND/src/ingestion/services/GraphWriter.ts · writeBatch](https://github.com/DLR-SC/VESA2/blob/976d12f80317cf1ef68a32cbaa8d681f99ca5536/BACKEND/src/ingestion/services/GraphWriter.ts)
- 학습에 쓰는 법: 대량 로그·궤적을 DB 에 적재할 때 건별 쓰기 대신 배치 쓰기, 재개 가능한 페이지 토큰 사용.
- 함정: ArangoDB 는 한 저장 호출에 같은 키가 두 번이면 거부 → 배치 내 dedupe 필요(주석)

