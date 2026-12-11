# 물체마다 공간트리 질의하지 않고 STRtree 한 번 질의 + 벡터화 intersects 한 번 (`single-query-batched-collision`)

- 분류: `contact-collision`
- 병목: `python-overhead`
- 사용 저장소: 1개

## 사례

### [hanruihua/ir-sim](../../analyses/hanruihua__ir-sim.md)

- 근거: [irsim/env/env_base.py · EnvBase._colliding_objects](https://github.com/hanruihua/ir-sim/blob/788a604c83220773866e08b8b7b65b89a93574b4/irsim/env/env_base.py)
- 학습에 쓰는 법: 개체 루프 안의 개별 질의를 배치 질의 하나로 바꿔 파이썬 오버헤드를 제거한다.

```
geoms = np.array([obj._geometry for obj in objects], dtype=object)
obj_idx, other_idx = tree.query(geoms)
keep = (obj_idx != other_idx) & ~unobstructed[other_idx]
```

