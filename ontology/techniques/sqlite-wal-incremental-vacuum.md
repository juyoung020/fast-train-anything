# SQLite WAL + synchronous NORMAL + 작은 청크 incremental_vacuum 백그라운드 회수 (`sqlite-wal-incremental-vacuum`)

- 분류: `data-pipeline`
- 병목: `serialization`, `tail-latency`
- 사용 저장소: 1개

## 사례

### [b14ckyy/Kite-GC](../../analyses/b14ckyy__Kite-GC.md)

- 근거: [src-tauri/src/flightlog/db.rs · PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL; incremental_vacuum(N)](https://github.com/b14ckyy/Kite-GC/blob/142fe50cf0ecef338daa438e64b49e487161ee80/src-tauri/src/flightlog/db.rs)
- 학습에 쓰는 법: 실험 결과·평가 기록을 SQLite 로 쌓을 때 WAL 로 읽기/쓰기 동시성 확보.
- 함정: 청크를 작게 해 쓰기 잠금을 짧게(SSD 수십 ms) 유지

