# 문자열 전체 글리프를 한 메시로 모아 1회 그리기 (`immediate-mesh-batching`)

- 분류: `memory-layout`
- 병목: `launch-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [nasa/Mirage.jl](../../analyses/nasa__Mirage.jl.md)

- 근거: [src/drawing.jl · get_immediate_mesh / update_mesh_vertices!](https://github.com/nasa/Mirage.jl/blob/0b812c44eb382e1d0659ccf133d08c7ce3637ae1/src/drawing.jl)
- 학습에 쓰는 법: 뷰어에서 개체 수천 개를 그릴 때 개체별 draw 대신 버퍼 하나로 모아 그리기

