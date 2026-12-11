# wilsonrljr/sysidentpy

## 개요
NARMAX 시스템 식별(FROLS·AOLS 등). Array API 디스패치로 NumPy/PyTorch/CuPy 를 같은 코드로. relevance: partial.

## 속도 주장 (docs/en/user-guide/how-to/array-api-benchmark.md, RTX 3080 Ti)
| 구성 | NumPy | PyTorch CPU | PyTorch CUDA | CuPy |
|---|---|---|---|---|
| FROLS fit n=1,000 | 6.25 s | 4.32 s | 1.73 s (3.61x) | 2.07 s |
| FROLS fit n=25,000 | 166.34 s | 103.07 s | 4.39 s (37.9x) | 5.50 s (30.2x) |
| AOLS fit n=25,000 | 10.36 s | 3.82 s | 1.55 s | - |
- NumPy 디스패치 오버헤드 평균 -1.5%(잡음). predict 는 백엔드 무관 ~0.06 s.

## 기법
1. **Array API 백엔드 디스패치** (`sysidentpy/_lib/_array_api.py`, `config_context`).
2. **재귀 예측 CPU 폴백** (`narmax_base.py::_predict_on_cpu`): y[t]←y[t-1] 루프는 GPU 런치 오버헤드가 지배 → 한 번에 CPU 로 옮겨 돌리고 원래 장치로 반환. 1-step 은 네이티브.
3. **속도+동등성 한 문서**: 백엔드 간 최대 차 ≤1.11e-15, 개발판=PyPI v0.8.0.

## 반면교사
ERR 루프 반복마다 `int(_to_numpy(xp.argmax(...)))` 호스트 추출 — 추정: GPU 에서 반복당 동기화. FROLS(200 s) vs AOLS(10 s): 알고리즘 선택 효과가 백엔드만큼 큼.

## 출처
- https://github.com/wilsonrljr/sysidentpy/blob/486612c9fa4f9f1c8f50f98ce375a651958320c5/docs/en/user-guide/how-to/array-api-benchmark.md
- https://github.com/wilsonrljr/sysidentpy/blob/486612c9fa4f9f1c8f50f98ce375a651958320c5/sysidentpy/narmax_base.py
- https://github.com/wilsonrljr/sysidentpy/blob/486612c9fa4f9f1c8f50f98ce375a651958320c5/sysidentpy/_lib/_array_api.py
- https://github.com/wilsonrljr/sysidentpy/blob/486612c9fa4f9f1c8f50f98ce375a651958320c5/sysidentpy/model_structure_selection/ofr_base.py
