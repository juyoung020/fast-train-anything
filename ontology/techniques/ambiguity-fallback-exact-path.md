# 반올림이 결과를 바꿀 수 있는 애매한 경우(스침·끝점·동거리)만 느린 단일 센서 경로로 — 배치 결과는 비트 동일 보장 (`ambiguity-fallback-exact-path`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 1개

## 사례

### [hanruihua/ir-sim](../../analyses/hanruihua__ir-sim.md)

- 근거: [irsim/lib/algorithm/ray_cast2d_batch.py · 모듈 docstring 'A scan that rounding could decide is ambiguous', 'Bit for bit'](https://github.com/hanruihua/ir-sim/blob/788a604c83220773866e08b8b7b65b89a93574b4/irsim/lib/algorithm/ray_cast2d_batch.py)
- 학습에 쓰는 법: 빠른 배치 경로를 넣을 때 애매 판정+정확 경로 대체로 기존 결과와 비트 동일을 유지해 학습 재현성을 지킨다.
- 함정: FMA·BLAS 를 쓰면 반올림이 달라져 비트 동일이 깨짐

```
# each crossing uses the same elementwise products in the same order, without
# fused or BLAS arithmetic, which rounds differently.
```

