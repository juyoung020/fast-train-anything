# deepseek-ai/smallpond
DuckDB+3FS 데이터 처리 DAG(상주 서비스 없음). `repartition(hash_by)` 후 파티션별 `partial_sql`. GraySort 110.5 TiB 를 30분14초(3.66 TiB/min, 50+25 노드).
- prefix-bit-bucket-shuffle: 키 앞 2바이트를 uint16 로 보아 버킷 셔플 → 파티션 내 정렬(polars/arrow/duckdb 선택). 
- zero-copy-framework-interop: gensort 출력을 /dev/shm 에서 읽어 `arrow.Array.from_buffers` 로 복사 없이 고정폭 바이너리 배열화.
학습 쓰임: 데이터 전처리(중복 제거·셔플)를 파티션 독립 작업으로.
출처: https://github.com/deepseek-ai/smallpond/blob/52ecc5e45535c7448f848bcb45b0da00d9484f81/benchmarks/gray_sort_benchmark.py
