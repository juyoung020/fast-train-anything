# SQLite WAL + synchronous NORMAL + background incremental_vacuum in small chunks (`sqlite-wal-incremental-vacuum`)

- Category: `data-pipeline`
- Bottleneck: `serialization`, `tail-latency`
- Repositories: 1

Also known as: SQLite WAL + synchronous NORMAL + small-chunk incremental_vacuum background reclamation

## Cases

### [b14ckyy/Kite-GC](../../analyses/b14ckyy__Kite-GC.md)

- Evidence: [src-tauri/src/flightlog/db.rs · PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL; incremental_vacuum(N)](https://github.com/b14ckyy/Kite-GC/blob/142fe50cf0ecef338daa438e64b49e487161ee80/src-tauri/src/flightlog/db.rs)
- Use in training: When accumulating experiment results and eval records in SQLite, use WAL for read/write concurrency.
- Pitfalls: Small chunks keep write locks short (tens of ms on SSD)

