# pylint-dev/pylint

## 개요
파이썬 정적 분석기. 계산 도메인과는 거리가 있지만 프로세스 병렬 구조와 CI 벤치 설계가 학습 인프라에 그대로 쓸 만해 partial.

## 속도 주장
| 주장 | 값 | 비고 |
|---|---|---|
| astroid 4.3 회귀(astropy test_quantity.py) | 9x 느려짐 | 다른 벤치는 못 잡음 |
| 콜드스타트 벽시계 변동 | 약 30% | GitHub 러너 잡음 |

## 기법
1. **작업자 초기화 시 1회 상태 전송** (`pylint/lint/parallel.py::_worker_initialize/check_parallel`): dill 린터를 initializer 로, 작업은 파일 경로만, map/reduce 병합.
2. **cgroup 인식 작업자 수** (`pylint/lint/run.py::_cpu_count`): cpu.max·cfs_quota·affinity 최소값, Windows 56 상한.
3. **명령어 수 CI 벤치** (`tests/benchmark/test_benchmarks.py`): CodSpeed 시뮬레이션, 콜드스타트만 walltime.

## 검증·측정
CodSpeed PR 벤치(콜그래프). 프레임워크만 벤치로 검사기 비용과 분리.

## 반면교사
대표 벤치만 두면 특정 입력 경로의 9배 회귀를 놓침 → 실제 패키지 파일 벤치 추가로 대응.

## 출처
- https://github.com/pylint-dev/pylint/blob/5152cda3daf7457accbda6e399debfb10d911376/pylint/lint/parallel.py
- https://github.com/pylint-dev/pylint/blob/5152cda3daf7457accbda6e399debfb10d911376/pylint/lint/run.py
- https://github.com/pylint-dev/pylint/blob/5152cda3daf7457accbda6e399debfb10d911376/tests/benchmark/test_benchmarks.py
- https://github.com/pylint-dev/pylint/blob/5152cda3daf7457accbda6e399debfb10d911376/pylint/lint/caching.py
