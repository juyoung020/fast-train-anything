# CI 벤치를 시간 대신 CPU 명령어 수(CodSpeed 시뮬레이션 (`instruction-count-ci-benchmark`)

- 분류: `measurement`
- 병목: `measurement-error`
- 사용 저장소: 1개

다른 이름: CI 벤치를 시간 대신 CPU 명령어 수(CodSpeed 시뮬레이션, --jobs 자식 프로세스 포함)로 측정해 러너와 무관하게 만들고, 시스템 호출이 중요한 콜드스타트만 벽시계로 따로 측정

## 사례

### [pylint-dev/pylint](../../analyses/pylint-dev__pylint.md)

- 근거: [tests/benchmark/test_benchmarks.py · 모듈 docstring / test_bench_cold_start (wall_clock) / test_bench_cold_start_in_process](https://github.com/pylint-dev/pylint/blob/5152cda3daf7457accbda6e399debfb10d911376/tests/benchmark/test_benchmarks.py), [tests/benchmark/test_benchmarks.py · _framework_only_linter / test_bench_framework_only_many_files / test_bench_framework_only_many_files_j2](https://github.com/pylint-dev/pylint/blob/5152cda3daf7457accbda6e399debfb10d911376/tests/benchmark/test_benchmarks.py)
- 학습에 쓰는 법: 커널·스텝 함수 회귀 검사는 명령어 수(결정적)로, 데이터 로딩·시작 시간은 벽시계로 분리해 CI 잡음 줄이기
- 함정: 시뮬레이션은 시스템 호출(디스크 읽기)을 빼므로 I/O·import 회귀는 벽시계 벤치로 따로 잡아야 함
- 함정: 대표 벤치만으로는 특정 입력 경로 회귀(astroid 4.3, 9배)를 놓칠 수 있음 - 실제 패키지 파일 벤치를 추가

```
CodSpeed measures most benchmarks in simulation mode: it counts the CPU
instructions of the test process and of the processes it starts, such as
``--jobs`` workers, instead of time.
```

