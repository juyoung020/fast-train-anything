# 공간축 S·축소축 R 을 "SSSRRSRS" 식 다단으로 쪼개 블록·vthread·스레드·레지스터에 대응 (`multi-level-tiling-sketch`)

- 분류: `cache-blocking`
- 병목: `cache-miss`, `memory-bandwidth`, `register-pressure`
- 사용 저장소: 1개

다른 이름: 공간축 S·축소축 R 을 "SSSRRSRS" 식 다단으로 쪼개 블록·vthread·스레드·레지스터에 대응, 지정 단계에 공유메모리 cache_read 를 넣어 협력 적재

## 사례

### [apache/tvm](../../analyses/apache__tvm.md)

- 근거: [src/s_tir/meta_schedule/schedule_rule/multi_level_tiling.cc · MultiLevelTilingObj::AddReadReuse / AddWriteReuse / TileLoopNest](https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/src/s_tir/meta_schedule/schedule_rule/multi_level_tiling.cc)
- 학습에 쓰는 법: 직접 짠 GEMM/합성곱 커널의 루프 구조(블록→스레드→레지스터 타일, K 루프 안 공유메모리 적재) 설계 틀로 쓴다
- 함정: max_innermost_factor 로 가장 안쪽 분할 크기를 제한(레지스터 폭증 방지), vector_load_lens 는 유효한 것만 남김

```
// Do cache_read
SBlockRV cache_read_block = sch->CacheRead(block_rv, i, config.scope, {block_rv});
// Insert cache_read block to the proper place
sch->ComputeAt(cache_read_block, loop_rv, true);
sch->Fuse(ffi::Array<LoopRV>{tensor_loops.end() - tensor_ndim, tensor_loops.end()});
AnnotateCooperativeFetching(&sch, cache_read_block);
```

