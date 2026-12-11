# DLR-SC/VESA2 (relevance: none)
과학 데이터 저장소 메타데이터를 OAI-PMH 등으로 수집해 ArangoDB 그래프에 넣고 시각 검색하는 웹앱.
기법이라 할 만한 것은 `BACKEND/src/ingestion/SyncOrchestrator.ts` 의 페이지 토큰 배치 수집(batchSize 100, 배치 간 1 s 대기)과 `GraphWriter.writeBatch` 의 배치 내 중복 제거 후 일괄 저장뿐.
테스트: jest + bruno.
출처: https://github.com/DLR-SC/VESA2/blob/976d12f80317cf1ef68a32cbaa8d681f99ca5536/BACKEND/src/ingestion/SyncOrchestrator.ts
