# UCBCFD/AirDbM

## 개요
Design-by-Morphing 익형 최적화(JCDE 2026) 동반 코드. 12개 기준 익형 가중합으로 형상을 만들고(파이썬), XFOIL 받음각 스캔으로 최대 양항비·실속 여유를 계산해 MATLAB `ga`(단일목적 2회) → `gamultiobj`(다목적) 를 parpool 128 워커로 돌린다. 학습 속도와 관련된 건 "블랙박스 병렬 평가 운용" 부분뿐이라 relevance partial.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| 설계변수 절반(25→12), 하이퍼볼륨 개선 | README.md | 벽시계 측정 없음, 수렴 품질 주장 |

## 기법
- **compact-basis-design-space (새)**: 전방 탐색으로 고른 12개 기준형상 가중합 → 차원 축소. `pyRunDbM/main.py` dbm_baseline_names_python.
- **parallel-population-evaluation**: `AirOptimizer.m` parpool(128) + UseParallel. 개체수 376 은 128 배수가 아님(추정: 마지막 묶음에 워커 유휴).
- **thread-oversubscription-guard (새)**: `maxNumCompThreads(1)` — 워커 128개 × 내부 스레드 과다 구독 방지.
- **multi-instance-isolated-sims**: `airfoil_wrapper.m` UUID 임시 폴더로 XFOIL 파일 충돌 방지.
- **coarse-probe-then-dense**: `airfoilEval/xfoil_scan.m` 1° 스캔 → 최대점 ±4칸만 0.25°.
- **resolution-escalation-retry (새)**: `airfoilEval/airfoil_func_calls.m` 패널 100/150/200 재시도.
- **failed-eval-penalty-value**: 실패·CL/CD>300 은 목적값 0.
- **persistent-disk-result-cache**: `pyRunDbM/airfoil_io.py` airfoil_pydb.pkl.
- **step-checkpoint-restart**: GAOutput_SO/MO.mat 로 이어 시작, `gaoutfun.m` 세대별 기록.

## 검증
테스트 없음. 최적화 결과 .mat, 재구성 MAE 표만.

## 안티패턴
- 평가마다 폴더 복사 + 파이썬 프로세스 + DB 1,600개 로드 + XFOIL 텍스트 입출력 — 전·후처리 비용이 큼(추정). 상주 워커가 기준형상을 메모리에 들고 있으면 줄어듦.
- `airfoil_func_calls.m` 루프: 성공 시에도 panel_level 이 오르고 3 에서 error_flag 77 로 덮일 수 있는 구조(코드 읽기 해석, 실행 확인 안 함).

## 출처
- https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/AirOptimizer.m
- https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/airfoil_wrapper.m
- https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/airfoilEval/airfoil_func_calls.m
- https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/airfoilEval/xfoil_scan.m
- https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/airfoilEval/xfoil_alpha.m
- https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/pyRunDbM/main.py
- https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/pyRunDbM/airfoil_io.py
- https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/gaoutfun.m
