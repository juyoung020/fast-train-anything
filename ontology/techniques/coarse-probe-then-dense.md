# 거친 각도 격자 탐침 후 점유 셀만 조밀 광선 (`coarse-probe-then-dense`)

- 분류: `algo-selection`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [radarsimx/radarsimpy](../../analyses/radarsimx__radarsimpy.md)

- 근거: [benchmarks/occupancy_ab.py · Method A (shipped) — AABB 를 margin = 0.5*tan(grid)*(range+radius) 만큼 키워 탐침](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/benchmarks/occupancy_ab.py)
- 학습에 쓰는 법: 센서·광선 시뮬에서 빈 공간에 광선 낭비 않도록 2단계(거친 점유→조밀) 샘플링
- 함정: 탐침 사이로 표적이 빠지지 않게 객체 공간에서 먼저 팽창(A안), 격자 팽창(B안)은 놓친 표적을 못 찾음

