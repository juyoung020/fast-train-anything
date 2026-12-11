# 전처리 파이프라인에 placeholder 를 두고 그 앞(결정적) 단계 결과를 오프라인 캐시, 뒤(확률적 증강)는 학습 중 (`cache-deterministic-prefix-offline`)

- 분류: `preprocessing-reduction`
- 병목: `dataloader-stall`, `preprocessing-cost`
- 사용 저장소: 1개

## 사례

### [google/seqio](../../analyses/google__seqio.md)

- 근거: [README.md · CacheDatasetPlaceholder, use_cached](https://github.com/google/seqio/blob/bfcf0676ed917cdb24dafab0ab8fc9fc4dce4e73/README.md), [seqio/scripts/cache_tasks_main.py · Beam 캐시 작업](https://github.com/google/seqio/blob/bfcf0676ed917cdb24dafab0ab8fc9fc4dce4e73/seqio/scripts/cache_tasks_main.py)
- 학습에 쓰는 법: 토큰화 등 고정 전처리를 학습 밖으로

