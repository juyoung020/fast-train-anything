# Store 10 Hz tracks as the base timeline, re-parse full resolution on demand into a disposable per-flight cache DB (`lowrate-index-hires-cache`)

- Category: `data-pipeline`
- Bottleneck: `memory-capacity`, `serialization`
- Repositories: 1

Also known as: Store a 10 Hz track as the default timeline; reparse full resolution on demand into a per-flight disposable cache DB

## Cases

### [b14ckyy/Kite-GC](../../analyses/b14ckyy__Kite-GC.md)

- Evidence: [src-tauri/src/flightlog/hires.rs · cache_path_for / HiresParseOutcome](https://github.com/b14ckyy/Kite-GC/blob/142fe50cf0ecef338daa438e64b49e487161ee80/src-tauri/src/flightlog/hires.rs)
- Use in training: Two-tier storage - always keep low-resolution indexes of bulk rollout/telemetry logs and regenerate full resolution from the source on request.

```
//! a flight's archived log re-parsed at FULL rate into a disposable per-flight SQLite file
//! under <db_dir>/hires-cache/. The 10 Hz track stays the replay timeline
```

