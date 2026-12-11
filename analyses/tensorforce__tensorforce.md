# tensorforce/tensorforce

## 개요
TF2 응용 RL 라이브러리(유지보수 종료). 그래프 컴파일과 병렬 환경 실행 방식이 참고점.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| 없음 | - | - |

## 기법
1. **고정 시그니처 tf.function** — `core/module.py::tf_function`, autograph=False.
2. **에이전트 호출 배치** — `execution/runner.py` `batch_agent_calls`.
3. **비차단 폴링** — `receive_execute()` None이면 건너뜀, 1 ms sleep.
4. **환경 자체 벡터화** — `is_vectorizable`.
5. **그래프 내 리플레이** — `core/memories/replay.py`.

## 검증·측정
- 단위 테스트.

## 반면교사
- sleep 폴링, 유지보수 종료.

## 출처
- https://github.com/tensorforce/tensorforce/blob/b05defa283d8054d3165740c74c6604aa38c81d4/tensorforce/execution/runner.py
- https://github.com/tensorforce/tensorforce/blob/b05defa283d8054d3165740c74c6604aa38c81d4/tensorforce/core/module.py
