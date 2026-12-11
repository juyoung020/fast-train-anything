# djl11/ivy 분석

- 커밋 82b4d67c8d8af9af7ace1d7a02bac9770b50628e / 별 14k / relevance: partial

## 개요
프레임워크 변환기 Ivy. `ivy/tracer` 는 대상 프레임워크 함수를 몽키패치해 호출 기록 → 출력에서 역방향으로 연결 → 필요한 연산만 남긴 그래프와 파이썬 소스 생성. `ivy/transpiler` 는 소스 대 소스 변환.

## 속도 주장
| 출처 | 원본 | 트레이스 | 조건 |
|---|---|---|---|
| tracer/README.md | ~0.57 ms | ~0.22 ms | 단발 time.time() |
| tracer/README.md | ~0.4957 s | ~0.0006 s | 원본은 첫 호출 |

## 기법
1. **트레이스·가지치기** (`wrapping.py`, `graph.py` `connect`, `source_gen.py`): 래퍼 로직·미사용 함수 제거.
2. **데이터 포맷 전치 끌어올리기** (`graph_optimizer.py` `DataFormatCheck/Apply`): TF data_format 인자를 가진 conv 블록을 찾아 블록 앞뒤에만 transpose.

## 반면교사
- 성능 표가 워밍업 없는 단발 측정 + 첫 호출 포함 비교 → 수백 배처럼 보이는 착시.

## 학습에 쓰는 법
추상화 계층이 깊은 환경 코드를 트레이스로 평탄화하는 아이디어. 측정은 반드시 워밍업 후 반복 중앙값.

## 출처
- https://github.com/djl11/ivy/blob/82b4d67c8d8af9af7ace1d7a02bac9770b50628e/ivy/tracer/README.md
- https://github.com/djl11/ivy/blob/82b4d67c8d8af9af7ace1d7a02bac9770b50628e/ivy/tracer/graph_optimizer.py
