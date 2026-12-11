# 식 트리 평가에 LoopVectorization(turbo) SIMD + Bumper 범프 할당기(실험적) (`simd-loopvectorization-eval`)

- 분류: `vectorization`
- 병목: `instruction-throughput`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [astroautomata/PySR](../../analyses/astroautomata__PySR.md)

- 근거: [pysr/sr.py · turbo: bool = False, bumper: bool = False](https://github.com/astroautomata/PySR/blob/a306393b1888d72fefab6c44b8ba3246a7c8fa67/pysr/sr.py)
- 학습에 쓰는 법: 작은 식/정책을 수많은 데이터 행에 평가할 때 SIMD 와 임시 버퍼 재사용으로 할당 비용을 없앤다.
- 함정: 일부 연산자 미지원, 실험적 기능

