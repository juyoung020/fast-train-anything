# 워커들이 보내는 KV 블록 저장·삭제 이벤트로 라우터가 전역 radix 트리(블록 해시 체인)를 유지해 요청마다 워커별 접두사 겹침 블록 수를 계산 (`kv-event-global-radix-index`)

- 분류: `scheduling-batching`
- 병목: `algorithmic-complexity`, `kv-cache-memory`, `preprocessing-cost`
- 사용 저장소: 1개

다른 이름: 워커들이 보내는 KV 블록 저장·삭제 이벤트로 라우터가 전역 radix 트리(블록 해시 체인)를 유지해 요청마다 워커별 접두사 겹침 블록 수를 계산, 한 워커만 남으면 조기 종료

## 사례

### [ai-dynamo/dynamo](../../analyses/ai-dynamo__dynamo.md)

- 근거: [lib/router/kv-indexer/src/radix_tree.rs · RadixTree::find_match_details_observing](https://github.com/ai-dynamo/dynamo/blob/b10c3e55026c7ca0e0246884ca2b64573fae161c/lib/router/kv-indexer/src/radix_tree.rs)
- 학습에 쓰는 법: 여러 롤아웃 워커에 같은 프롬프트 접두사를 가진 요청을 몰아 주어 프리필 재계산을 줄인다(GRPO 그룹 샘플링 라우팅)
- 함정: 노드는 Rc<RefCell> 단일 스레드 소유 — 병렬화는 트리를 샤드로 쪼개서 한다(아래)

```
if active.is_empty()
    || edge_match_len < node.state.edge.len()
    || matched_depth == sequence.len()
    || (early_exit && active.len() == 1)
{
    break;
}
```

