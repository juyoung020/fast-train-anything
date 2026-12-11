# 크기를 지수+상위 비트(가수) 빈으로 나눠 해제 블록을 재사용하는 장치 메모리 풀 (`binned-memory-pool`)

- 분류: `memory-layout`
- 병목: `host-sync`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [inducer/pyopencl](../../analyses/inducer__pyopencl.md)

- 근거: [src/mempool.hpp · memory_pool::bin_number, alloc_size](https://github.com/inducer/pyopencl/blob/2a79474f598139298ddc29d08af71e86e8a62f34/src/mempool.hpp), [pyopencl/tools.py · MemoryPool, ImmediateAllocator](https://github.com/inducer/pyopencl/blob/2a79474f598139298ddc29d08af71e86e8a62f34/pyopencl/tools.py)
- 학습에 쓰는 법: 크기가 매번 바뀌는 임시 버퍼(가변 길이 에피소드)도 할당 API 호출 없이 재사용
- 함정: 빈 경계로 올림해 내부 단편화(최대 1/2^leading_bits)

```
signed l = static_cast<signed>(bitlog2(size));
size_type shifted = signed_right_shift(size, l-signed(m_leading_bits_in_bin_id));
size_type chopped = shifted & mantissa_mask();
return (l << m_leading_bits_in_bin_id) | chopped;
```

