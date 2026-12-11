# 셀 정렬 순서대로 위치·속도·밀도 등 SoA 배열을 재배치(reorderDataD)해 이웃 루프의 읽기를 연속으로 (`sort-by-world-for-locality`)

- 분류: `memory-layout`
- 병목: `cache-miss`, `uncoalesced-access`
- 사용 저장소: 3개

다른 이름: 리셋 그래프에서 아키타입을 WorldID 로 정렬하는 노드(queueSortByWorld) / 메가커널 안에서 CUB 원스위프 기수 정렬로 행을 world id 순으로 재배치 / 셀 정렬 순서대로 위치·속도·밀도 등 SoA 배열을 재배치(reorderDataD)해 이웃 루프의 읽기를 연속으로

## 사례

### [Emerge-Lab/gpudrive](../../analyses/Emerge-Lab__gpudrive.md)

- 근거: [src/sim.cpp · queueSortByWorld](https://github.com/Emerge-Lab/gpudrive/blob/aa48a431ed127a37610cc2176db30ec73d0c55df/src/sim.cpp)
- 학습에 쓰는 법: 리셋으로 개체가 생성·삭제된 뒤 world 단위 지역성 복원

### [projectchrono/chrono](../../analyses/projectchrono__chrono.md)

- 근거: [src/chrono_fsi/sph/physics/SphCollisionSystem.cu · reorderDataD](https://github.com/projectchrono/chrono/blob/795dff3cc702996b03ac7bac1fa8042d1eb2c81f/src/chrono_fsi/sph/physics/SphCollisionSystem.cu)
- 학습에 쓰는 법: 공간적으로 가까운 개체를 메모리상 인접하게 두어 이웃 계산 캐시 적중
- 함정: 재배치 비용 매 스텝 — 원래 순서 맵(OriginalToSortedD)으로 결과 되돌리기 필요

```
sortedPosRadD[tid] = posRadVal; sortedVelMasD[tid] = velMasVal;   // __restrict__ 입력·출력
```

### [shacklettbp/madrona](../../analyses/shacklettbp__madrona.md)

- 근거: [src/mw/device/sort_archetype.cpp · BlockRadixRankMatchEarlyCountsCustom](https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/device/sort_archetype.cpp)
- 학습에 쓰는 법: 같은 환경의 개체를 인접 행에 모아 world 단위 루프의 캐시 적중률 확보
- 함정: 정렬 자체 비용 — 생성·삭제가 많은 스텝 뒤에만

```
inline constexpr int RADIX_BITS = 8;   // 4패스로 32비트 키
// Copied and modified from AgentRadixSortOnesweep in CUB to support megakernel
```

