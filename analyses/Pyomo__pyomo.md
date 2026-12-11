# Pyomo/pyomo

## 개요
파이썬 대수 모델링 언어. 학습 고속화와 직접 관련은 적지만 "파이썬 식 트리를 빠르게 처리"하는 기법과 성능 회귀 측정 방법이 참고 가치가 있다.

## 속도 주장
없음(examples/performance 에 JuMP 논문 벤치 모델 재현).

## 기법
1. **자기 등록 타입 디스패치** (`pyomo/repn/util.py::BeforeChildDispatcher`): `__missing__`이 등록 함수를 반환 → 처음 본 타입만 검사.
2. **템플릿 제약 소스 생성 + exec** (`pyomo/repn/linear_template.py::_build_evaluator`): 인덱스 루프와 `linear_indices.append(...)`를 코드로 생성해 한 번 컴파일.
3. **APPSI 영속 솔버 증분 갱신** (`pyomo/contrib/appsi/base.py::UpdateConfig`): 변경분만 반영, 고정 변수를 파라미터로 취급해 제약 구조 불변.
4. **블록 삼각화** (`incidence_analysis/scc_solver.py`).
5. **2차 항 지연 식별, quicksum** (문서 `performance.rst`).
6. **유의성 기반 성능 비교** (`scripts/performance/compare.py`): z=1.645(95%), gc.collect 2회, sha·diff·플랫폼 기록.

## 검증·측정
pytest 매트릭스, `scripts/performance`, `HierarchicalTimer`.

## 반면교사
특별히 없음.

## 출처
- https://github.com/Pyomo/pyomo/blob/f5a9400141d36269810ce104f17e89fb9c95a912/pyomo/repn/util.py
- https://github.com/Pyomo/pyomo/blob/f5a9400141d36269810ce104f17e89fb9c95a912/pyomo/repn/linear_template.py
- https://github.com/Pyomo/pyomo/blob/f5a9400141d36269810ce104f17e89fb9c95a912/pyomo/contrib/appsi/base.py
- https://github.com/Pyomo/pyomo/blob/f5a9400141d36269810ce104f17e89fb9c95a912/pyomo/contrib/incidence_analysis/scc_solver.py
- https://github.com/Pyomo/pyomo/blob/f5a9400141d36269810ce104f17e89fb9c95a912/scripts/performance/compare.py
