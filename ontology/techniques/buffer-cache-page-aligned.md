# 페이지 단위 정렬 + 크기별 버퍼 캐시 재사용, 메모리 압박 시 캐시 회수, 작은 버퍼는 힙에서 (`buffer-cache-page-aligned`)

- 분류: `memory-layout`
- 병목: `memory-capacity`, `tail-latency`
- 사용 저장소: 1개

## 사례

### [ml-explore/mlx](../../analyses/ml-explore__mlx.md)

- 근거: [mlx/backend/metal/allocator.cpp · MetalAllocator::malloc](https://github.com/ml-explore/mlx/blob/245dac1470d9179e0de202fb14455556cbe539b4/mlx/backend/metal/allocator.cpp)
- 학습에 쓰는 법: GPU 학습 버퍼는 캐싱 할당자 + 한도 설정으로 할당 지연과 메모리 압박을 함께 관리
- 함정: 캐시 한도(set_cache_limit)를 안 정하면 통합 메모리를 다른 프로세스와 경쟁

```
if (size > vm_page_size)
    size = vm_page_size * ((size + vm_page_size - 1) / vm_page_size);
MTL::Buffer* buf = buffer_cache_.reuse_from_cache(size);
block_limit_ = std::min(1.5 * max_rec_size, 0.95 * memsize);
```

