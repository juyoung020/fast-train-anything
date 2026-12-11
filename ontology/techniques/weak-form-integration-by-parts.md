# 시험함수 적분+부분적분으로 미분을 시험함수에 옮겨 잡음 데이터 미분 회피 (`weak-form-integration-by-parts`)

- 분류: `problem-structure`
- 병목: `numerical-drift`, `sample-efficiency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [dynamicslab/pysindy](../../analyses/dynamicslab__pysindy.md)

- 근거: [pysindy/_weak.py · _derivative_weights / SemiTerm](https://github.com/dynamicslab/pysindy/blob/c4421fcec275c8f4cc5c1e93bebb961b212067ae/pysindy/_weak.py)
- 학습에 쓰는 법: 실측 잡음 궤적에서 동역학을 식별할 때 수치미분 대신 약형식 회귀로 강건하게 만든다.
- 함정: 부분영역(subdomain) 선택이 결과에 영향(_make_domains)

```
Libraries are flattened via distributive property, then integrated by parts
to move derivatives onto test function.
```

