# 매 스텝 반복되는 텐서 협상 결과를 캐시하고 랭크 간에는 캐시 비트만 비트 AND 로 합의 (`response-cache-bitvector`)

- 분류: `launch-sync`
- 병목: `host-sync`, `latency-bound`
- 사용 저장소: 1개

## 사례

### [horovod/horovod](../../analyses/horovod__horovod.md)

- 근거: [horovod/common/controller.cc · ComputeResponseList (CacheCoordinator, record_hit, CoordinateCacheAndState)](https://github.com/horovod/horovod/blob/369fe98d228e40c374e21a65fb2028e2a78bd0dc/horovod/common/controller.cc), [horovod/common/response_cache.h · ResponseCache](https://github.com/horovod/horovod/blob/369fe98d228e40c374e21a65fb2028e2a78bd0dc/horovod/common/response_cache.h)
- 학습에 쓰는 법: 매 스텝 같은 모양의 통신이면 메타데이터 협상을 한 번만 하고 이후 재사용(그래프 캡처와 같은 발상)
- 함정: barrier 요청은 절대 캐시하지 않음, 정체(stall)된 캐시 텐서는 무효화

```
auto cache_ = response_cache_.cached(message);
if (cache_ == ResponseCache::CacheState::HIT) {
  uint32_t cache_bit = response_cache_.peek_cache_bit(message);
  cache_coordinator.record_hit(cache_bit);
...
CoordinateCacheAndState(cache_coordinator);
```

