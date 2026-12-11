# nasa/fmdtools

## 개요
시스템 회복력(고장 모델) 시뮬레이션. 고장·파라미터 표본 시나리오를 이산 시간으로 반복 실행. 계산 자체는 순수 파이썬이라 관련도 partial — 시나리오 묶음 실행을 줄이는 구조가 쓸 만하다.

## 속도 주장
없음.

## 기법
1. **공칭 스냅샷 분기(staged)** (`sim/propagate.py::MultiEventSimulation.run_nom/gen_inputs`): 공칭 1회 실행 중 고장 시각마다 모델 사본 → 고장 시나리오는 그 시각부터. 공통 접두 구간 중복 제거.
2. **Pool.imap 시나리오 병렬** (`MultiSimulation.pool_runner`).
3. **track 로 이력 축소** (`analyze/history.py::History.init_att`).
4. **메모리 사전 점검** (`check_hist_memory/check_mdl_memory`): 바이트 x 시나리오 수 > max_mem 이면 즉시 실패.

## 검증·측정
staged/non-staged 결과 동일성 독테스트, 예제별 pytest. 벤치 없음.

## 반면교사
풀 작업자에 모델 사본 + 공칭 이력 전체를 시나리오마다 피클 전송(추정: 큰 이력에서 직렬화 병목).

## 출처
- https://github.com/nasa/fmdtools/blob/ffe664030e724d3cf5f7da6effb9c3659e2a9b49/src/fmdtools/sim/propagate.py
- https://github.com/nasa/fmdtools/blob/ffe664030e724d3cf5f7da6effb9c3659e2a9b49/src/fmdtools/analyze/history.py
- https://github.com/nasa/fmdtools/blob/ffe664030e724d3cf5f7da6effb9c3659e2a9b49/src/fmdtools/define/container/base.py
