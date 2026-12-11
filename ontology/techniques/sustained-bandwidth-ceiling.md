# 캐시 4배 이상 배열·첫 반복 제외·최선 시간으로 지속 메모리 대역폭 천장을 정의(바이트는 커널별 2·2·3·3 배열) (`sustained-bandwidth-ceiling`)

- 분류: `measurement`
- 병목: `measurement-error`, `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [jeffhammond/STREAM](../../analyses/jeffhammond__STREAM.md)

- 근거: [stream.c · STREAM_ARRAY_SIZE, bytes[4], main (for k=1; k<NTIMES)](https://github.com/jeffhammond/STREAM/blob/6703f7504a38a8da96b353cadafa64d3c2d7a2d3/stream.c)
- 학습에 쓰는 법: CPU 환경 시뮬·리플레이 버퍼 처리의 '대역폭 효율 = 실측 바이트/시간 ÷ STREAM Triad'로 남은 여지 판단
- 함정: 쓰기 할당(RFO) 트래픽은 세지 않음 — 실제 버스 트래픽은 Copy/Scale에서 1.5배, Add/Triad에서 1.33배
- 함정: 2의 거듭제곱 근처 크기는 캐시 세트 충돌 → OFFSET으로 배열 간격 조정
- 함정: 초기화를 병렬로 해야 NUMA 첫 접촉으로 메모리가 각 소켓에 배치됨

```
(a) Each array must be at least 4 times the size of the available cache memory.
static double bytes[4] = { 2*sizeof(STREAM_TYPE)*N, 2*..., 3*..., 3*... };
for (k=1; k<NTIMES; k++) /* note -- skip first iteration */
#pragma omp parallel for
for (j=0; j<STREAM_ARRAY_SIZE; j++) a[j] = 1.0;   // 병렬 첫 접촉(NUMA 배치)
```

