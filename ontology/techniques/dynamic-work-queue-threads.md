# 뮤텍스 보호 카운터로 요소를 하나씩 꺼내는 동적 스레드 스케줄링, 요소 버퍼는 스레드별 사전 할당 (`dynamic-work-queue-threads`)

- 분류: `cpu-parallel`
- 병목: `load-imbalance`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [smdogroup/tacs](../../analyses/smdogroup__tacs.md)

- 근거: [src/TACSAssembler_thread.cpp · TACSAssembler::schedPthreadJob, assembleRes_thread](https://github.com/smdogroup/tacs/blob/3bd1f4dfc415aec3e58a2dec3d48219cb393635c/src/TACSAssembler_thread.cpp)
- 학습에 쓰는 법: CPU 다중 환경 수집에서 비용이 고르지 않은 환경을 정적 분할 대신 큐로 분배
- 함정: 전역 잔차 더하기에 tacs_mutex 잠금 → 스레드 늘수록 경합
- 함정: 요소 하나 단위 꺼내기라 스케줄링 오버헤드가 요소 비용 대비 클 수 있음

```
if (assembler->numCompletedElements < total_size) {
  *index = assembler->numCompletedElements;
  assembler->numCompletedElements += 1;
}
// To avoid allocating memory inside the element loop ...
```

