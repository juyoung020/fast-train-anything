# 같은 필드점이 긴 연속 구간으로 반복되면 구간별로 한 번 계산 후 확장(4096 광선 이상, 평균 구간 64 이상) (`run-length-dedup-compute`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개

## 사례

### [optiland/optiland](../../analyses/optiland__optiland.md)

- 근거: [optiland/fields/field_types/_runs.py · FieldRuns.expand](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/optiland/fields/field_types/_runs.py)
- 학습에 쓰는 법: 배치에 중복 입력(같은 목표·같은 초기조건)이 많으면 고유값만 계산 후 확장
- 함정: Torch 경로는 사용 안 함(반복값을 통한 기울기 합산 순서가 달라짐)

```
# The runs are found by the bits of the field coordinates, not by their values: -0.0 == 0.0,
# but the tangent of -0.0 is -0.0.
```

