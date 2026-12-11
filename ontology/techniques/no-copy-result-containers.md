# 결과 컨테이너에 _copy=False 로 복사 없이 extend (`no-copy-result-containers`)

- 분류: `memory-layout`
- 병목: `memory-roundtrip`
- 사용 저장소: 1개

## 사례

### [nasa/progpy](../../analyses/nasa__progpy.md)

- 근거: [src/progpy/predictors/monte_carlo.py · outputs.extend(z, _copy=False)](https://github.com/nasa/progpy/blob/69d625fff76f554f83b43f4f3cc55d6b59eb0f0f/src/progpy/predictors/monte_carlo.py)
- 학습에 쓰는 법: 롤아웃 버퍼 누적 시 방어적 복사 제거.

