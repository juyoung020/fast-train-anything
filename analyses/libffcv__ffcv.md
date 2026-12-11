# libffcv/ffcv 분석

커밋 3a12966b3afe3a81733a732e633317d747bfaac7 · 2024-06 이후 정체

## 개요
데이터셋을 페이지 구조 단일 파일(.beton)로 바꾸고, 전처리를 Numba 로 컴파일해 스레드로 돌리는 로더.

## 속도 주장
| 설정 | 시간 | top-1 |
|---|---|---|
| RN50 16 에폭 8xA100 | 14.9분 | 0.738 |
| RN50 88 에폭 8xA100 | 77.2분 | 0.784 |
(레시피 효과 포함)

## 기법 (전처리 줄이기 관점)
- **JIT 전처리 (jit-compiled-data-pipeline)**: `njit(fastmath, nogil, parallel)` → 프로세스 직렬화 없이 스레드 병렬.
- **조회표 정규화 (lookup-table-normalize)**: `table[(x-mean)/std]` 256 항목, GPU 는 `output = table[input*3 + i%3]` — uint8 로 전송 후 GPU 에서 변환.
- **준무작위 순서 (page-aware-quasi-random-order)**, **페이지 프리페치 스케줄 (page-prefetch-schedule)**: 첫·마지막 사용 배치로 슬롯 재사용, 3 배치 앞 프리페치.
- **사전 할당 슬롯 (preallocated-batch-slots)**: batches_ahead+2 슬롯, 슬롯별 CUDA 스트림.

## 함정
numba·torch 스레드 수를 같이 바꿈 → 과다 구독 주의. 분산 준무작위 미구현.

## 출처
- https://github.com/libffcv/ffcv/blob/3a12966b3afe3a81733a732e633317d747bfaac7/ffcv/pipeline/compiler.py
- https://github.com/libffcv/ffcv/blob/3a12966b3afe3a81733a732e633317d747bfaac7/ffcv/traversal_order/quasi_random.py
- https://github.com/libffcv/ffcv/blob/3a12966b3afe3a81733a732e633317d747bfaac7/ffcv/memory_managers/process_cache/schedule.py
- https://github.com/libffcv/ffcv/blob/3a12966b3afe3a81733a732e633317d747bfaac7/ffcv/transforms/normalize.py
- https://github.com/libffcv/ffcv/blob/3a12966b3afe3a81733a732e633317d747bfaac7/ffcv/loader/epoch_iterator.py
