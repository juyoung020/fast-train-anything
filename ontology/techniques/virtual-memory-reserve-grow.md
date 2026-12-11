# 큰 가상주소를 예약해 두고 필요한 만큼만 물리 메모리 매핑해 키우기 (`virtual-memory-reserve-grow`)

- 분류: `memory-layout`
- 병목: `memory-capacity`, `memory-roundtrip`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [shacklettbp/madrona](../../analyses/shacklettbp__madrona.md)

- 근거: [src/mw/device/state.cpp · resizeArchetype (alloc->mapMemory(grow_base, ...))](https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/device/state.cpp)
- 학습에 쓰는 법: 개체 수가 변하는 환경에서 realloc+복사 없이 버퍼를 키움(포인터 안정)
- 함정: 예약 상한(reservedRows)을 넘으면 assert — 상한 설계 필요

```
void *grow_base = (char *)column_base + cur_mapped_bytes;
alloc->mapMemory(grow_base, mapped_bytes_diff);
```

