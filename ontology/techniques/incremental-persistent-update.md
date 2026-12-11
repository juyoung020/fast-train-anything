# 영속 솔버 인터페이스가 추가·삭제·변경된 제약/변수/파라미터만 솔버에 반영(검사 항목별 끄기 옵션) (`incremental-persistent-update`)

- 분류: `warm-start-continuation`
- 병목: `serialization`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [Pyomo/pyomo](../../analyses/Pyomo__pyomo.md)

- 근거: [pyomo/contrib/appsi/base.py · UpdateConfig (check_for_new_or_removed_constraints, update_params, treat_fixed_vars_as_params)](https://github.com/Pyomo/pyomo/blob/f5a9400141d36269810ce104f17e89fb9c95a912/pyomo/contrib/appsi/base.py), [pyomo/contrib/appsi/README.md · Design Decisions (변수 고정이 제약 구조를 바꾸지 않게)](https://github.com/Pyomo/pyomo/blob/f5a9400141d36269810ce104f17e89fb9c95a912/pyomo/contrib/appsi/README.md), [pyomo/contrib/appsi/cmodel/src/nl_writer.cpp · C++ NL 작성기](https://github.com/Pyomo/pyomo/blob/f5a9400141d36269810ce104f17e89fb9c95a912/pyomo/contrib/appsi/cmodel/src/nl_writer.cpp)
- 학습에 쓰는 법: 롤아웃마다 조금씩 바뀌는 최적화(MPC·QP 안전 필터)는 모델 재생성 대신 파라미터만 갱신
- 함정: 확신이 있을 때만 검사를 끄라는 문서 경고(update_params 등)

```
# Fixing variables does not change the structure of a constraint (linear, quadratic, etc.)
# Making this decision means we do not need to update constraints when variables become fixed.
```

