# jeffhammond/STREAM

## 개요
McCalpin STREAM 미러. Copy(a=b)·Scale(a=q·b)·Add(a=b+c)·Triad(a=b+q·c), OpenMP.

## 기법
- `sustained-bandwidth-ceiling`: 배열 ≥ 캐시 4배, NTIMES=10 중 첫 반복 제외 최선 시간, 바이트 2/2/3/3 배열(RFO 미포함 — 실제 트래픽은 더 큼), OFFSET으로 2의 거듭제곱 충돌 회피, `checkSTREAMresults` 검증.
- `numa-interleave-bandwidth`: 병렬 초기화 첫 접촉.

## 학습에 쓰는 법
CPU 쪽 대역폭 효율의 분모 = STREAM Triad.

## 출처
- https://github.com/jeffhammond/STREAM/blob/6703f7504a38a8da96b353cadafa64d3c2d7a2d3/stream.c
