# DLR-RM/RAFCON 분석

- 커밋 9c51f9676e59478f8d105114d60a11dbe1fabaf5 / 별 213 / EPL-1.0 / relevance: none
- 계층 상태기계 로봇 프로그래밍 도구(DLR RMC). 동시성 상태(Barrier/Preemptive)를 스레드로 실행하고 join.
- 학습 고속화 무관. 참고: 실행 이력을 큐 + 단일 소비자 스레드로 기록(`source/rafcon/core/execution/consumer_manager.py`), 성능 테스트 `tests/performance/`.
- 출처: https://github.com/DLR-RM/RAFCON/blob/9c51f9676e59478f8d105114d60a11dbe1fabaf5/source/rafcon/core/execution/consumer_manager.py
