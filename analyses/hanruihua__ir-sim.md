# hanruihua/ir-sim

## 개요
2D 로봇 내비게이션 시뮬. 센서·충돌을 파이썬 루프에서 배치로 바꾼 설계 문서가 매우 꼼꼼하다(비트 동일 유지).

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| 없음 | - | - |

## 기법
1. **배치 레이캐스트, 첫 요청자가 전체 캐스트** — `lib/algorithm/ray_cast2d_batch.py`.
2. **외접원 + 3변 검사** — 같은 파일, 정리 증명 포함.
3. **애매 판정 → 정확 경로** — 비트 동일 유지(FMA·BLAS 배제).
4. **STRtree 단일 질의 충돌** — `env/env_base.py::_colliding_objects`.
5. **numba 선택 커널** — `cast_kernel` `njit(cache=True, nogil=True)`.
6. **headless 모드** — 렌더 경로 no-op.

## 검증·측정
- 단일 경로와 비트 동일 대조.

## 반면교사
- 해당 없음.

## 출처
- https://github.com/hanruihua/ir-sim/blob/788a604c83220773866e08b8b7b65b89a93574b4/irsim/lib/algorithm/ray_cast2d_batch.py
- https://github.com/hanruihua/ir-sim/blob/788a604c83220773866e08b8b7b65b89a93574b4/irsim/env/env_base.py
