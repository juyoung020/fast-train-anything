# 와도가 있는 곳에만 계산 요소(라그랑주 입자) 배치 (`compute-where-active`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [byuflowlab/FLOWUnsteady](../../analyses/byuflowlab__FLOWUnsteady.md)

- 근거: [README.md · uses computational elements only where there is vorticity](https://github.com/byuflowlab/FLOWUnsteady/blob/66d986673b5fce034d594127fa3b41c4dbd58e9b/README.md)
- 효과: claim: 메쉬 LES 대비 약 100배; source: README.md; conditions: 비슷한 정확도(정성)
- 학습에 쓰는 법: 공간 전체 격자 대신 관심 현상을 따라가는 입자 표현

