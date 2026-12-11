# 메시 쌍의 수천 접촉을 (법선 구간×2D 극점 방향) + 구간별 최대 깊이 + 복셀별 최대 깊이 슬롯으로 대표 부분집합만 남김 (`contact-reduction-slots`)

- 분류: `contact-collision`
- 병목: `algorithmic-complexity`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [newton-physics/newton](../../analyses/newton-physics__newton.md)

- 근거: [newton/_src/geometry/contact_reduction.py · module docstring (Spatial Extreme Slots / Per-Bin Max-Depth / Voxel-Based Depth)](https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/newton/_src/geometry/contact_reduction.py), [newton/_src/geometry/contact_reduction_global.py · GlobalContactReducer](https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/newton/_src/geometry/contact_reduction_global.py)
- 학습에 쓰는 법: 메시 접촉이 많은 조작 과제에서 솔버 행 수·메모리를 상한으로 묶음
- 함정: CI 는 dodecahedron 만 검증, 다른 다면체는 실험적
- 함정: 구간 경계 근처 접촉은 법선이 움직이면 그룹이 바뀜(기억 없음)

```
NORMAL_BINNING_POLYHEDRON = "dodecahedron"
NUM_SPATIAL_DIRECTIONS = 6
# 상수는 wp.static() 으로 커널에 박힘 — 런타임 오버헤드 0, 바꾸면 재시작
```

