# 한 번만 읽는 스트림(KV)은 TMA EVICT_FIRST 캐시 힌트로 L2 오염 방지 (`tma-cache-hint-evict-first`)

- 분류: `memory-layout`
- 병목: `cache-miss`, `instruction-throughput`, `memory-bandwidth`
- 사용 저장소: 2개

다른 이름: TMA 1D 대량 비동기 복사(cp.async.bulk) + mbarrier 완료 + L2 캐시 힌트(적재 evict_first, 저장 evict_normal) / 한 번만 읽는 스트림(KV)은 TMA EVICT_FIRST 캐시 힌트로 L2 오염 방지

## 사례

### [deepseek-ai/DeepEP](../../analyses/deepseek-ai__DeepEP.md)

- 근거: [deep_ep/include/deep_ep/common/ptx.cuh · tma_load_1d / tma_store_1d / tma_store_reduce_add_f32](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/deep_ep/include/deep_ep/common/ptx.cuh)
- 학습에 쓰는 법: 토큰·관측 묶음처럼 큰 연속 블록 이동은 스레드별 적재 대신 TMA 한 명령으로, 다시 안 쓸 데이터는 evict_first
- 함정: TMA 저장 전에 fence.proxy.async.shared::cta 필요(tma_store_fence), Hopper 이상

```
// NOTES: normally, the loaded part will be evicted soon
"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
// NOTES: normally, the stored part will be used soon
"cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%0], [%1], %2, %3;"
"cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;"
```

### [deepseek-ai/FlashMLA](../../analyses/deepseek-ai__FlashMLA.md)

- 근거: [docs/20250422-new-kernel-deep-dive.md · Cache hints (CacheHintSm90::EVICT_FIRST)](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/docs/20250422-new-kernel-deep-dive.md)
- 학습에 쓰는 법: 재사용 없는 대용량 스트림(리플레이 버퍼 순회)은 evict-first 로 재사용 데이터의 L2 자리를 지킨다
- 함정: 효과는 실험으로 확인(문서), 재사용되는 데이터엔 쓰면 안 됨

