# 메가커널 안에서 CUB 원스위프 기수 정렬로 행을 world id 순으로 재배치 (`sort-by-world-for-locality`)

- 분류: `memory-layout`
- 병목: `cache-miss`, `uncoalesced-access`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [shacklettbp/madrona](../../analyses/shacklettbp__madrona.md)

- 근거: [src/mw/device/sort_archetype.cpp · BlockRadixRankMatchEarlyCountsCustom](https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/device/sort_archetype.cpp)
- 학습에 쓰는 법: 같은 환경의 개체를 인접 행에 모아 world 단위 루프의 캐시 적중률 확보
- 함정: 정렬 자체 비용 — 생성·삭제가 많은 스텝 뒤에만

```
inline constexpr int RADIX_BITS = 8;   // 4패스로 32비트 키
// Copied and modified from AgentRadixSortOnesweep in CUB to support megakernel
```

