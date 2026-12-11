# 바디·액추에이터를 (관절 유형, 트리 레벨) 키로 묶어 그룹마다 vmap — 순차 트리 순회를 균질 배치로 (`group-by-type-vmap`)

- 분류: `vectorization`
- 병목: `branch-divergence`, `python-overhead`
- 사용 저장소: 1개

## 사례

### [google-deepmind/mujoco](../../analyses/google-deepmind__mujoco.md)

- 근거: [mjx/mujoco/mjx/_src/scan.py · flat](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/mjx/mujoco/mjx/_src/scan.py), [mjx/mujoco/mjx/_src/scan.py · body_tree](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/mjx/mujoco/mjx/_src/scan.py)
- 학습에 쓰는 법: 이질적 개체(관절 종류·형상 종류)는 종류별로 묶어 분기 없는 배치 연산
- 함정: 그룹 수만큼 연산이 커지고 XLA 그래프가 커짐(컴파일 시간)

```
key = key_fn(typ_ids); key_typ_ids.setdefault(key, {})...
for _, typ_ids in sorted(key_typ_ids.items()):
    y = _nvmap(f, *[_take(arg, typ_ids[typ]) ...])
```

