# gerlero/foamlib

## 개요
OpenFOAM 케이스·파일 파이썬 라이브러리. CFD 를 학습/최적화 루프에 붙이는 접착층.

## 속도 주장
README 그림: 100만 셀 volVectorField 읽기를 경쟁 패키지와 비교(수치는 그림에만). `benchmark/benchmark.py` 가 timeit.repeat 로 측정.

## 기법
1. **정규식 검증 + NumPy 일괄 변환** (`_parser.py`): `_POSSIBLE_FLOAT` 로 숫자 블록 확인 후 `np.fromstring(sep=" ")`, 이진은 `np.frombuffer(...).copy()`.
2. **이진 쓰기** (`_encoding.py` `tobytes`).
3. **CPU 예산 비동기 실행** (`_cases/async_.py`): `asyncio.Condition` 으로 `max_cpus` 예약, `run_all`.
4. **Slurm 비동기 제출** (`_cases/slurm.py`).

## 출처
- https://github.com/gerlero/foamlib/blob/7d082beaead1883a0be73e83a19f2b388add3d03/src/foamlib/_files/_parsing/_parser.py
- https://github.com/gerlero/foamlib/blob/7d082beaead1883a0be73e83a19f2b388add3d03/src/foamlib/_cases/async_.py
- https://github.com/gerlero/foamlib/blob/7d082beaead1883a0be73e83a19f2b388add3d03/benchmark/benchmark.py
