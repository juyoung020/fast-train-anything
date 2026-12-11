# 배열이 OS 할당 임계(Windows 약 1 MB VirtualAlloc)를 넘지 않게 65536 광선 단위로 분할 추적 (`allocator-aware-chunking`)

- 분류: `cache-blocking`
- 병목: `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [optiland/optiland](../../analyses/optiland__optiland.md)

- 근거: [optiland/surfaces/_chunked_trace.py · trace_in_parts (_CHUNK_SIZE, _MIN_RAYS, _ENABLED)](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/optiland/surfaces/_chunked_trace.py)
- 효과: claim: 100만 광선 추적 약 3배(Windows); source: docs/developers_guide/performance_internals.rst; conditions: Linux 에선 1.4~1.6배 느려 비활성
- 학습에 쓰는 법: NumPy 기반 CPU 시뮬에서 거대 임시 배열 대신 할당기 임계 아래 조각으로 처리
- 함정: 플랫폼마다 반대 효과 — 측정 후 플랫폼별로 켬
- 함정: 전체 광선에 걸친 결정(뉴턴 허용오차 바닥, 흡수 여부)은 조각마다 보고해 다르면 전체로 재추적

```
# Each new array of that size then pays a page fault for each page.
```

