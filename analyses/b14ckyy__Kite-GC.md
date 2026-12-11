# b14ckyy/Kite-GC 분석

- 커밋 142fe50cf0ecef338daa438e64b49e487161ee80 / 별 133 / Rust+Svelte / relevance: none
- 크로스플랫폼 지상관제(Tauri). 학습·시뮬 고속화 무관.
- 참고 기법: 10 Hz 색인 + 전체 해상도 일회용 캐시 재파싱(`src-tauri/src/flightlog/hires.rs`), SQLite WAL·incremental_vacuum(`db.rs`), INAV 디코더 기준 비교 테스트(`inav/compare_test.rs`).
- 출처: https://github.com/b14ckyy/Kite-GC/blob/142fe50cf0ecef338daa438e64b49e487161ee80/src-tauri/src/flightlog/hires.rs , https://github.com/b14ckyy/Kite-GC/blob/142fe50cf0ecef338daa438e64b49e487161ee80/src-tauri/src/flightlog/db.rs
