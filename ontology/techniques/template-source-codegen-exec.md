# 인덱스 템플릿 제약을 한 번 파이썬 소스(for 루프 + linear_indices.append)로 생성·exec 해 모든 인덱스에 재사용 (`template-source-codegen-exec`)

- 분류: `codegen`
- 병목: `algorithmic-complexity`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [Pyomo/pyomo](../../analyses/Pyomo__pyomo.md)

- 근거: [pyomo/repn/linear_template.py · LinearTemplateRepn._build_evaluator / _build_evaluator_fcn / compile](https://github.com/Pyomo/pyomo/blob/f5a9400141d36269810ce104f17e89fb9c95a912/pyomo/repn/linear_template.py), [pyomo/core/expr/template_expr.py · 템플릿 식](https://github.com/Pyomo/pyomo/blob/f5a9400141d36269810ce104f17e89fb9c95a912/pyomo/core/expr/template_expr.py)
- 학습에 쓰는 법: 반복 구조(개체마다 같은 식)를 개체별 트리 순회 대신 한 번 생성한 코드로 일괄 평가(원본→생성 커널의 파이썬판)
- 함정: 계수가 상수면 repr 로 박고 아니면 to_string — 생성 코드와 원식 동치 검사가 필요

```
ans.append(indent + f'linear_indices.append({k})')
ans.append(indent + f'linear_data.append({coef})')
exec(fcn, env)
```

