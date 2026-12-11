# PyDMD/PyDMD

## 개요
DMD 변형 모음(별 1.3k). 시계열 스냅숏에서 저차 선형 동역학을 추출 — 시스템 식별·대리 동역학·모델 기반 RL 사전 모델 재료.

## 속도 주장
없음.

## 기법
1. **SVHT 랭크** — `utils.py::_svht`.
2. **무작위 분해** — `compute_rqb`(power_iters, oversampling), `rdmd.py`, 압축 DMD `cdmd.py`(uniform/sparse/normal/sample 압축 행렬).
3. **TLSQ** — `compute_tlsq` 잡음 편향 제거.
4. **BOP-DMD** — `bopdmd.py`: 전체 데이터 optdmd 해 `e_0` 로 각 부트스트랩 시도 warm start, `parallel_bagging` 은 Dask Delayed, 실패 시도 제외.
5. **VarPro + LM** — `_variable_projection`, 정체 감지.

## 검증·측정
- 단위 테스트(추정).

## 출처
- https://github.com/PyDMD/PyDMD/blob/024464ff667e4b0226f9ecbe933bc67f3fe21e81/pydmd/utils.py
- https://github.com/PyDMD/PyDMD/blob/024464ff667e4b0226f9ecbe933bc67f3fe21e81/pydmd/bopdmd.py
- https://github.com/PyDMD/PyDMD/blob/024464ff667e4b0226f9ecbe933bc67f3fe21e81/pydmd/cdmd.py
