# 가중치 동기화 때 생성 엔진 접두사 캐시를 비우고 전송과 겹쳐 대기 (`prefix-cache-reset-on-weight-sync`)

- 분류: `kv-cache`
- 병목: `correctness-risk`
- 사용 저장소: 1개

## 사례

### [OpenRLHF/OpenRLHF](../../analyses/OpenRLHF__OpenRLHF.md)

- 근거: [openrlhf/trainer/ray/ppo_actor.py · broadcast_to_vllm](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/trainer/ray/ppo_actor.py)
- 학습에 쓰는 법: 접두사 캐시로 GRPO 그룹 프롬프트를 재사용하면서도 정책 갱신 정합성 유지
- 함정: 비우지 않으면 이전 정책 KV 로 생성 → 조용한 오프폴리시

```
for engine in self.vllm_engines:
    cache_reset_refs.append(engine.reset_prefix_cache.remote())
torch.cuda.empty_cache()
self._weight_transfer.send_weights()
if cache_reset_refs:
    ray.get(cache_reset_refs)
```

