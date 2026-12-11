# pytorch/executorch 분석

## 개요
PyTorch 온디바이스 런타임. torch.export → EXIR(edge dialect) → 메모리 계획·위임 → .pte(flatbuffer). 커밋 `5c1e0df`.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| 코어 런타임 약 50kB | docs/source/kernel-library-selective-build.md | 크기 수치 |

## 기법
1. **greedy 메모리 계획** (`exir/memory_planning.py::greedy/pick_shared_obj`). 수명이 안 겹치는 공유 객체 중 크기 차가 가장 작은 것에 배정, 공유 객체 크기는 max로 키움, 마지막에 오프셋 확정. `Verifier`가 겹침 검사.
2. **파티셔너 위임** (`backends/xnnpack/partition/xnnpack_partitioner.py`) — 연산자별 제약 함수로 지원 판단.
3. **무복사 external** (`XNNExecutor::prepare_args`) — 텐서 데이터 포인터 그대로, 형상만 재전파.
4. **이식형 C++ 규칙** — malloc/new/스레드/예외/컨테이너 금지, PAL로 시간·로그 주입.
5. **선택 빌드** — 모델 op info → 집계 → 커널 리졸버.

## 반면교사
- 공유 객체 선형 탐색(TODO).

## 출처
- https://github.com/pytorch/executorch/blob/5c1e0df609ffae5c6373f5fbbebb28de1ddb6efd/exir/memory_planning.py
- https://github.com/pytorch/executorch/blob/5c1e0df609ffae5c6373f5fbbebb28de1ddb6efd/backends/xnnpack/partition/xnnpack_partitioner.py
- https://github.com/pytorch/executorch/blob/5c1e0df609ffae5c6373f5fbbebb28de1ddb6efd/backends/xnnpack/runtime/XNNExecutor.cpp
- https://github.com/pytorch/executorch/blob/5c1e0df609ffae5c6373f5fbbebb28de1ddb6efd/docs/source/portable-cpp-programming.md
- https://github.com/pytorch/executorch/blob/5c1e0df609ffae5c6373f5fbbebb28de1ddb6efd/docs/source/kernel-library-selective-build.md
