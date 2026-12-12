# 부하 불균형이 절대·상대 임계를 둘 다 넘으면 최소 부하 워커 (`two-tier-load-cache-routing`)

- 분류: `scheduling-batching`
- 병목: `gpu-idle`, `load-imbalance`, `tail-latency`
- 사용 저장소: 1개

다른 이름: 부하 불균형이 절대·상대 임계를 둘 다 넘으면 최소 부하 워커, 아니면 KV 겹침(장치 + 가중 호스트 블록)이 임계 이상인 최소 부하 워커, 둘 다 아니면 최소 부하

## 사례

### [ai-dynamo/dynamo](../../analyses/ai-dynamo__dynamo.md)

- 근거: [lib/router/plugins/builtin/src/two_tier_cost_fn.rs · two-tier cost function](https://github.com/ai-dynamo/dynamo/blob/b10c3e55026c7ca0e0246884ca2b64573fae161c/lib/router/plugins/builtin/src/two_tier_cost_fn.rs)
- 학습에 쓰는 법: 롤아웃 워커 배정에서 캐시 재사용과 GPU 유휴 방지를 같이 노릴 때의 규칙
- 함정: 캐시 친화만 따르면 한 워커에 쏠려 나머지 GPU 가 논다 — 부하 게이트가 그걸 막는다

```
//! 1. Load tier: if active-request spread exceeds `balance_abs_threshold` and the largest count
//!    exceeds `balance_rel_threshold` times the smallest, select the least-loaded worker.
//! 2. Cache tier: otherwise, if the largest *effective* KV overlap is strictly greater than
//!    `cache_threshold` of the request's block count, select the least-loaded worker holding that
```

