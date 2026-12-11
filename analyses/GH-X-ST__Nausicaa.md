# GH-X-ST/Nausicaa 분석

- 커밋 78e75e8d1c710569ac5aff081053e34d57f5d45a / 별 8 / MIT / relevance: partial

## 개요
임페리얼 석사 연구: 소형 글라이더가 불확실한 실내 상승기류를 0.10 s 마다 검증된 짧은 기동 프리미티브를 골라 통과. 파이썬 3.12 + MATLAB. 스트립 이론 동역학(`flight_dynamics.py`), LQR 프리미티브, GP 바람장.

## 기법
1. **청크·재개·체크섬 아카이브** (`dense_archive_*`).
2. **메모리 인지 워커 수** (`worker_count_decision`): CPU 수, 워커당 메모리, 상한, 이유 기록.
3. **충실도 사다리** W0~W3 (`env_surrogate.py`, lru_cache 로 바람장 로딩 캐시).
4. **유한차분 스텝 사다리** (`solve_step_size.py`).
5. 설정 계약 검사: 롤아웃 dt 가 0.020 s 아니면 오류.

## 학습에 쓰는 법
대량 시나리오 평가 아카이브는 청크+해시로 재개, 병렬 워커는 메모리 예산 기반, 환경 충실도는 사다리.

## 출처
- https://github.com/GH-X-ST/Nausicaa/blob/78e75e8d1c710569ac5aff081053e34d57f5d45a/03_Control/03_Primitives/dense_archive_runtime.py
- https://github.com/GH-X-ST/Nausicaa/blob/78e75e8d1c710569ac5aff081053e34d57f5d45a/03_Control/04_Scenarios/env_surrogate.py
- https://github.com/GH-X-ST/Nausicaa/blob/78e75e8d1c710569ac5aff081053e34d57f5d45a/02_Glider_Design/F_analysis/solve_step_size.py
- https://github.com/GH-X-ST/Nausicaa/blob/78e75e8d1c710569ac5aff081053e34d57f5d45a/03_Control/03_Primitives/prim_roll.py
