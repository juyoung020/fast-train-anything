# 10 Hz 트랙을 기본 타임라인으로 저장하고 전체 해상도는 필요할 때 비행별 일회용 캐시 DB 로 재파싱 (`lowrate-index-hires-cache`)

- 분류: `data-pipeline`
- 병목: `memory-capacity`, `serialization`
- 사용 저장소: 1개

## 사례

### [b14ckyy/Kite-GC](../../analyses/b14ckyy__Kite-GC.md)

- 근거: [src-tauri/src/flightlog/hires.rs · cache_path_for / HiresParseOutcome](https://github.com/b14ckyy/Kite-GC/blob/142fe50cf0ecef338daa438e64b49e487161ee80/src-tauri/src/flightlog/hires.rs)
- 학습에 쓰는 법: 대량 롤아웃·텔레메트리 로그를 저해상도 색인으로 늘 보관하고, 전체 해상도는 요청 때 원본에서 재생성하는 2단 저장.

```
//! a flight's archived log re-parsed at FULL rate into a disposable per-flight SQLite file
//! under <db_dir>/hires-cache/. The 10 Hz track stays the replay timeline
```

