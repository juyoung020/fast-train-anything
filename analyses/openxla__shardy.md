# openxla/shardy — 분할 전파·분할기

커밋 `0d92e32d7e3eb2101665383d2f8ece50e4107050`. 문서와 패스 일부를 읽음. relevance partial(다중 장치 전용).

## 기법
1. **충돌 해결 계층** (`sharding-propagation-priority`) — 사용자 우선순위 반복 → 연산 우선순위(원소별·reshape 먼저) → 공격적(메모리↓ 통신↑) → 기본.
2. **인자 기반 규칙** (`factor-based-sharding-rule`) — 차원 대신 factor 따라 전파, reshape 는 복합 인자.
3. **명시적 재분할 → 집합통신** (`explicit-reshard-to-collectives`).
4. **MPMD 파이프라인 스케줄** (`pipeline-schedule-control-deps`) — happens-before 비교자 → 제어 의존 → 위상 정렬.
5. **단계 재계산** (`rematerialize-to-peak-memory`) — `-mpmd-remat-fragment`.

## 출처
- https://github.com/openxla/shardy/blob/0d92e32d7e3eb2101665383d2f8ece50e4107050/docs/propagation.md
- https://github.com/openxla/shardy/blob/0d92e32d7e3eb2101665383d2f8ece50e4107050/docs/mpmd/mpmd_optimize_passes.md
- https://github.com/openxla/shardy/blob/0d92e32d7e3eb2101665383d2f8ece50e4107050/shardy/dialect/sdy/transforms/export/reshard_to_collectives.cc
