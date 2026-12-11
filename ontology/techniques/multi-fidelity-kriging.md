# 저충실도 표본 다수 + 고충실도 소수로 자기회귀 다충실도 크리깅(MFK) (`multi-fidelity-kriging`)

- 분류: `surrogate-optimization`
- 병목: `sample-efficiency`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [SMTorg/smt](../../analyses/SMTorg__smt.md)

- 근거: [smt/applications/mfk.py · MFK](https://github.com/SMTorg/smt/blob/2352b4b040a3e72bebd9dd0f10a518943e57b21c/smt/applications/mfk.py), [smt/applications/mfkpls.py · MFKPLS](https://github.com/SMTorg/smt/blob/2352b4b040a3e72bebd9dd0f10a518943e57b21c/smt/applications/mfkpls.py)
- 학습에 쓰는 법: 짧은 학습·거친 시뮬(저충실도) 결과를 많이, 긴 학습(고충실도)을 조금 섞어 대리모델을 만든다.
- 함정: 충실도 간 상관이 낮으면 이득 없음

