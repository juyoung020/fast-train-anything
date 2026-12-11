# 점×면 브로드캐스트 계산을 메모리 상한(약 5e5 원소) 크기 덩어리로 나눠 처리 (`chunked-broadcast-geometry-queries`)

- 분류: `memory-layout`
- 병목: `memory-capacity`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [LSDOlab/lsdo_geo](../../analyses/LSDOlab__lsdo_geo.md)

- 근거: [lsdo_geo/core/geometry/signed_distance.py · compute_solid_angles_3d](https://github.com/LSDOlab/lsdo_geo/blob/a52d21599ddf41c970a4df10caaa28ed4f27bd85/lsdo_geo/core/geometry/signed_distance.py)
- 학습에 쓰는 법: 대형 배치 브로드캐스트 연산은 중간 텐서 크기로 덩어리 크기를 정해 메모리 폭발 없이 벡터화 유지.
- 함정: 공간 자료구조(BVH 등) 없이 O(점×면) 전수 계산

```
chunk_size = max(1, min(100, int(5e5 // max(len(faces), 1))))
for i in range(0, num_pts, chunk_size):
    q_chunk = query_pts[i : i + chunk_size, None, :]  # (C, 1, 3)
```

