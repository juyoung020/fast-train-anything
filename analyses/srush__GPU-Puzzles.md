# srush/GPU-Puzzles — CUDA 14개 퍼즐 + 메모리 접근 횟수 채점

## 개요
Sasha Rush의 CUDA 입문 퍼즐. Numba CUDA 문법으로 Map → Zip → Guard → Broadcast → Blocks → Shared → Pooling → Dot → 1D Conv → Prefix Sum → Axis Sum → Matmul을 푼다. 실제 GPU 대신 파이썬 시뮬레이터(lib.py)가 스레드마다 전역/공유 메모리 읽기·쓰기 횟수를 세고, 퍼즐별 상한과 비교해 점수를 낸다. 성능 수치는 없다.

## 속도 주장
없음(교육용).

## 기법
### 1. 메모리 접근 횟수 채점 (memory-access-count-scoring, 새 기법)
- `CudaProblem.score` 는 `in_reads / out_writes / shared_reads / shared_writes` 를 스레드별로 세어 "Score (Max Per Thread)" 표로 보여 준다.
- 의미: 실행 시간 측정 없이도 "이 설계안은 스레드당 HBM 읽기가 몇 번인가"를 셀 수 있다. 타일링·smem 재사용 효과를 GPU 없이 미리 확인하는 방법.
- 함정: 병합(coalescing)과 뱅크 충돌은 반영되지 않는다. 횟수만 맞고 실제로는 느릴 수 있다.

### 2. smem 스텐실 재사용 (shared-memory-stencil-cache)
Pooling·1D Conv·Matmul 퍼즐에서는 블록 입력을 smem에 한 번 올리고 이웃 스레드가 재사용한다. 채점표에서 Global Reads가 1로 내려가는 것으로 확인된다.

## 검증·측정
`problem.check()` 가 기대 출력과 비교한다.

## 학습 고속화 적용
- 새 커널을 짤 때 CUDA 작성 전에 접근 횟수 모델을 먼저 세운다(추정: 시뮬 격자 커널의 스레드당 HBM 왕복 수 비교에 유용).

근거: https://github.com/srush/GPU-Puzzles/blob/b3c4b237d7f0dc6d82055b753c8ea6e0cbb845eb/lib.py
