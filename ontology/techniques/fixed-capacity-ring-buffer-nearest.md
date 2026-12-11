# 고정 용량 링버퍼 + 단조 타임스탬프 이분 탐색(할당 없음), toArray 는 dirty 플래그 캐시 (`fixed-capacity-ring-buffer-nearest`)

- 분류: `memory-layout`
- 병목: `memory-capacity`, `postprocessing-cost`
- 사용 저장소: 1개

## 사례

### [altnautica/ADOSMissionControlGCS](../../analyses/altnautica__ADOSMissionControlGCS.md)

- 근거: [src/lib/ring-buffer.ts · RingBuffer.nearest / RingBuffer.push](https://github.com/altnautica/ADOSMissionControlGCS/blob/8b8d195d105855973dbb8b7c679132732628a5f5/src/lib/ring-buffer.ts)
- 학습에 쓰는 법: 학습 로그·관측 이력을 고정 용량 순환 버퍼로 두고 시점 질의를 복사 없이 처리한다.
- 함정: 타임스탬프 단조성 전제 - 깨지면 이분 탐색 결과 오류

```
* Binary search over the logical order, which is valid because pushes are
* monotonic in time for every buffer in the telemetry store. Allocates
* nothing: `toArray()` would copy the whole buffer per lookup, and these
* are read on the frame path.
```

