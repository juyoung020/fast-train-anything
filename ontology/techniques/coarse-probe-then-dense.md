# 받음각 1° 거친 스캔 후 최대점 주변만 0.25° 세밀 스캔 (`coarse-probe-then-dense`)

- 분류: `algo-selection`
- 병목: `algorithmic-complexity`, `wallclock-eval-cost`
- 사용 저장소: 2개

다른 이름: 거친 각도 격자 탐침 후 점유 셀만 조밀 광선 / 받음각 1° 거친 스캔 후 최대점 주변만 0.25° 세밀 스캔

## 사례

### [UCBCFD/AirDbM](../../analyses/UCBCFD__AirDbM.md)

- 근거: [airfoilEval/xfoil_scan.m · alpha_step_coarse = 1 / alpha_step_fine = 0.25 / alpha_count_fine_CLD = 4](https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/airfoilEval/xfoil_scan.m)
- 학습에 쓰는 법: 비싼 스윕은 거친 격자로 위치를 찾고 관심 구간만 촘촘히
- 함정: 거친 최대와 세밀 최대 차이가 15 넘거나 2° 넘게 이동하면 실패 처리(error_flag) — 다봉 곡선에서 놓칠 수 있음

```
[CLD,CL,alpha_list,~] = xfoil_loop(alpha_start,alpha_end,alpha_step_coarse,miss_threshold,foilname);
[CLD_max_coarse,index_CLD_max_coarse] = max(CLD);
```

### [radarsimx/radarsimpy](../../analyses/radarsimx__radarsimpy.md)

- 근거: [benchmarks/occupancy_ab.py · Method A (shipped) — AABB 를 margin = 0.5*tan(grid)*(range+radius) 만큼 키워 탐침](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/benchmarks/occupancy_ab.py)
- 학습에 쓰는 법: 센서·광선 시뮬에서 빈 공간에 광선 낭비 않도록 2단계(거친 점유→조밀) 샘플링
- 함정: 탐침 사이로 표적이 빠지지 않게 객체 공간에서 먼저 팽창(A안), 격자 팽창(B안)은 놓친 표적을 못 찾음

