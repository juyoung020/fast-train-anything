# the-dual-space/pymoo

## 개요
진화형 단일·다목적 최적화(NSGA-II/III, MOEA/D, GA, DE, CMA-ES, PSO). 핫스팟은 Cython/C++ + 파이썬 대체, 정렬·HV 는 moocore 위임. relevance: partial (진화 전략 기반 정책·HPO 탐색).

## 속도 주장
없음(`tests/benchmark/run_native_biobj.py` 스크립트만).

## 기법
1. **컴파일 판 + 파이썬 판 이중 등록** (`pymoo/functions/__init__.py`): 함수 이름 → {python, cython} 표, `auto` 모드면 컴파일 판. 없으면 warnings 경고.
2. **Cython 검사 끄기 + libcpp vector** (`functions/compiled/non_dominated_sorting.pyx`).
3. **moocore 위임** (`util/nds/non_dominated_sorting.py`): 255 목적 이하·기본 dominator 일 때 `pareto_rank`, HV 도 moocore.
4. **2목적 정렬 스윕** (`_fast_biobjective_nondominated_sort`): lexsort 후 두 번째 목적 최소값 비교. 추정: 전선 수 K 에 대해 O(N·K).
5. **부분 정렬 조기 중단**: `n_stop_if_ranked`.
6. **이미 평가된 개체 건너뛰기** (`core/evaluator.py`).
7. **개체군 벡터 평가 / 러너** (`core/problem.py`, `docs/source/parallelization/*`): starmap, joblib, PyTorch/JAX GPU. JAX 는 float64 켜야 함.
8. **견고한 종료** (`termination/default.py`): xtol/ftol/cv 를 period 창으로.

## 학습에 쓰는 법
ES·GA 로 정책 탐색 시 개체군 = 배치 환경 한 번, 생존 부모 재평가 생략(잡음 고려), 파레토 계산은 네이티브.

## 출처
- https://github.com/the-dual-space/pymoo/blob/e0c04bd5ba420111d31662e624f2f43c53f10425/pymoo/functions/__init__.py
- https://github.com/the-dual-space/pymoo/blob/e0c04bd5ba420111d31662e624f2f43c53f10425/pymoo/functions/compiled/non_dominated_sorting.pyx
- https://github.com/the-dual-space/pymoo/blob/e0c04bd5ba420111d31662e624f2f43c53f10425/pymoo/util/nds/non_dominated_sorting.py
- https://github.com/the-dual-space/pymoo/blob/e0c04bd5ba420111d31662e624f2f43c53f10425/pymoo/functions/standard/non_dominated_sorting.py
- https://github.com/the-dual-space/pymoo/blob/e0c04bd5ba420111d31662e624f2f43c53f10425/pymoo/core/evaluator.py
- https://github.com/the-dual-space/pymoo/blob/e0c04bd5ba420111d31662e624f2f43c53f10425/pymoo/termination/default.py
