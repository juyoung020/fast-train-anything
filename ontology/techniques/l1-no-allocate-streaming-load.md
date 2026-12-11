# 한 번만 읽는 원격·스트리밍 데이터는 ld.global.nc.L1::no_allocate 로 L1 오염 없이 적재 (`l1-no-allocate-streaming-load`)

- 분류: `memory-layout`
- 병목: `cache-miss`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [deepseek-ai/DeepEP](../../analyses/deepseek-ai__DeepEP.md)

- 근거: [deep_ep/include/deep_ep/common/ptx.cuh · ld.L1::no_allocate.L2::cache_hint.global.nc.v4.s32](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/deep_ep/include/deep_ep/common/ptx.cuh)
- 학습에 쓰는 법: 리플레이 버퍼 표본 추출처럼 한 번 읽고 버리는 대량 적재는 L1 미할당 + 16B 벡터 적재
- 함정: nc(읽기 전용 경로)는 같은 커널이 그 주소를 쓰면 정의되지 않은 동작 — 다른 GPU 가 쓰는 버퍼에 쓰는 것은 의도적인 비표준 사용

```
"  @p ld.L1::no_allocate.L2::cache_hint.global.nc.v4.s32 {%0, %1, %2, %3}, [%4], %7;\n\t"
asm volatile("ld.acquire.sys.L1::no_allocate.global.u32 %0, [%1];" ...);
```

