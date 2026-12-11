# 메시 접촉을 법선 bin×공간 극단·bin별 최대 깊이·복셀별 최대 깊이 슬롯으로 대표 부분집합만 유지 (`contact-reduction-binning`)

- 분류: `memory-layout`
- 병목: `algorithmic-complexity`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [newton-physics/newton](../../analyses/newton-physics__newton.md)

- 근거: [newton/_src/geometry/contact_reduction.py · MAX_CONTACTS_PER_PAIR / Contact Reduction Strategy](https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/newton/_src/geometry/contact_reduction.py), [newton/_src/geometry/contact_reduction_global.py · GlobalContactReducer](https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/newton/_src/geometry/contact_reduction_global.py)
- 학습에 쓰는 법: 메시-메시 접촉이 많은 조작 환경에서 쌍당 접촉 수를 상한해 메모리·솔버 비용을 고정.
- 함정: 기본 dodecahedron 설정만 CI 검증
- 함정: 상수 변경은 프로세스 재시작 필요(커널 캐시)

```
1. Spatial Extreme Slots (NUM_NORMAL_BINS x NUM_SPATIAL_DIRECTIONS) ... builds the convex hull / support polygon boundary
2. Per-Bin Max-Depth Slots ... deeply penetrating contacts from any normal direction are never dropped
3. Voxel-Based Depth Slots ... preventing sudden contact jumps
... consumed via wp.static() in kernels, so there is zero runtime overhead
```

