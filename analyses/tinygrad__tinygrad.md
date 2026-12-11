# tinygrad/tinygrad — 작은 텐서 컴파일러

커밋 `2fd7d3f80f6e58c9a7c04510e8c499c2cb12305d`.

## 기법
1. **측정 빔 탐색** (`measured-beam-search-early-stop`) — `search.py::beam_search`: 후보 동작을 프로세스 풀에서 병렬 컴파일(타임아웃 10초, uop 3000 상한), 동일 바이너리 제거, 최소 연산량 1000배 초과 제거, 현재 최선 3배 넘으면 측정 중단, 개선 0.01µs 미만이면 종료, 결과 디스크 캐시.
2. **L2 비우고 측정** (`l2-flush-before-timing`).
3. **손 규칙** (`rule-based-schedule-fallback`) — `heuristic.py`: TC → matvec(행당 8스레드·스레드당 4행·블록 4) → 작은 출력 축소 local 16 그룹 → upcast 3/4(최대 32).
4. **텐서코어 패딩** (`pad-strides-to-alignment`) — TC_OPT=2, BEAM PADTO 32.
5. **TinyJit** (`cuda-graph-capture`) — 두 번째 호출 캡처, 이후 재생.
6. **아레나 메모리 계획** (`liveness-buffer-reuse`) — `memory.py`: TLSF 하위 할당, 복사/계산 버퍼 레인 분리(거짓 의존 방지), 복사 버퍼 생존 연장.

## 학습에 쓰는 법
커널 튜닝 도구를 직접 만들 때 병렬 컴파일·조기 중단·바이너리 중복 제거·캐시. 학습 스텝은 두 번째 호출에서 캡처.

## 반면교사
복사·계산 버퍼 같은 풀 재사용 → 겹치기 붕괴.

## 출처
- https://github.com/tinygrad/tinygrad/blob/2fd7d3f80f6e58c9a7c04510e8c499c2cb12305d/tinygrad/codegen/opt/search.py
- https://github.com/tinygrad/tinygrad/blob/2fd7d3f80f6e58c9a7c04510e8c499c2cb12305d/tinygrad/codegen/opt/heuristic.py
- https://github.com/tinygrad/tinygrad/blob/2fd7d3f80f6e58c9a7c04510e8c499c2cb12305d/tinygrad/engine/jit.py
- https://github.com/tinygrad/tinygrad/blob/2fd7d3f80f6e58c9a7c04510e8c499c2cb12305d/tinygrad/codegen/memory.py
