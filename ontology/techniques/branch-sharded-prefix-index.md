# 얕은 라우팅 접두사 트리만 공유하고 깊은 가지는 앵커로 스레드 풀(또는 원격) 샤드에 나눠 각 샤드가 단일 소유로 잠금 없이 갱신·조회 (`branch-sharded-prefix-index`)

- 분류: `thread-sync-reduction`
- 병목: `lock-contention`, `preprocessing-cost`, `thread-oversubscription`
- 사용 저장소: 1개

## 사례

### [ai-dynamo/dynamo](../../analyses/ai-dynamo__dynamo.md)

- 근거: [lib/router/kv-indexer/src/branch_sharded.rs · BranchShardedIndexer, anchor_for_parent](https://github.com/ai-dynamo/dynamo/blob/b10c3e55026c7ca0e0246884ca2b64573fae161c/lib/router/kv-indexer/src/branch_sharded.rs)
- 학습에 쓰는 법: 공유 자료구조를 큰 락 하나로 보호하는 대신 키 공간을 샤드로 나눠 샤드당 한 스레드가 소유(액터 모델)
- 함정: 앵커 중복 제거 맵(worker_anchor_index, DashMap)이 단일 진실 원천 — 워커 제거 시 정리 누락 주의

```
//! [`BranchShardedIndexer`] owns a bounded routing prefix tree.  It can answer
//! shallow drained reads and route depth-boundary suffixes through explicit
//! backend anchors, while keeping the public branch-sharded indexer API.
```

