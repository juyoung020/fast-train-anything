# 광선을 256개 블록으로 나눠 블록이 모든 면을 통과하는 동안 버퍼를 L1/L2 에 상주, 최종 전파도 16384 묶음 직후 수행 (`cache-resident-ray-blocks`)

- 분류: `cache-blocking`
- 병목: `cache-miss`, `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [optiland/optiland](../../analyses/optiland__optiland.md)

- 근거: [optiland/backend/numpy_backend/_trace_kernel.py · _trace_blocks / _propagate_past_last_surface](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/optiland/backend/numpy_backend/_trace_kernel.py)
- 학습에 쓰는 법: 개체 배치를 캐시 크기 블록으로 나눠 블록 단위로 스텝 전체(여러 단계)를 처리 — CPU 시뮬의 연산자별 전체 배열 왕복 제거
- 함정: _FINAL_PART 는 블록 크기의 배수여야 함

```
# For each block, each surface runs short loops over the rays of the block ...
# These loops vectorize, and the buffers of a block stay in the L1 or L2 cache
```

