# 매 요청 읽기·드문 쓰기 테이블은 리더 카운트를 스레드 인덱스별 8개 샤드로 분산한 RwLock (`reader-sharded-rwlock`)

- 분류: `thread-sync-reduction`
- 병목: `cache-miss`, `lock-contention`
- 사용 저장소: 1개

다른 이름: 매 요청 읽기·드문 쓰기 테이블은 리더 카운트를 스레드 인덱스별 8개 샤드로 분산한 RwLock — 읽기 때 모든 코어가 같은 캐시 라인을 쓰는 경합 제거, 쓰기는 전 샤드 잠금

## 사례

### [ai-dynamo/dynamo](../../analyses/ai-dynamo__dynamo.md)

- 근거: [lib/router/slot-tracker/src/sharded_lock.rs · ShardedRwLock](https://github.com/ai-dynamo/dynamo/blob/b10c3e55026c7ca0e0246884ca2b64573fae161c/lib/router/slot-tracker/src/sharded_lock.rs)
- 학습에 쓰는 법: 정책 버전·워커 목록처럼 모든 액터가 매 스텝 읽고 학습기만 가끔 쓰는 공유 상태에 적용
- 함정: 쓰기 비용이 샤드 수만큼 커진다 — 쓰기가 드문(토폴로지 변경) 경우에만

```
/// With a single reader
/// count, every read acquisition writes the same cache line from every core.
/// `ShardedLock` spreads readers across eight per-thread shards, chosen by
/// thread index rather than CPU, which reduces reader contention;
```

