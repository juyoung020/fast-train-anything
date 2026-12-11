# DAVE-ML 공력 데이터·식을 파이썬 모듈로 변환(표는 ndsplines 보간) (`daveml-to-code`)

- 분류: `codegen`
- 병목: `correctness-risk`, `developer-time`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [nasa/simupy-flight](../../analyses/nasa__simupy-flight.md)

- 근거: [simupy_flight/parse_daveml.py · ProcessDaveML / ndsplines.make_interp_spline](https://github.com/nasa/simupy-flight/blob/70754e6916afc206e8c0abb386d1a9c98bf8f561/simupy_flight/parse_daveml.py)
- 학습에 쓰는 법: 표준 공력 모델 파일에서 표·식을 자동 생성해 학습용 고속 구현과 기준 구현을 같은 원천에서

