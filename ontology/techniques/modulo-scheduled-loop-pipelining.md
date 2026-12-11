# 루프 본문 연산에 단계(stage) 번호를 매겨 프롤로그·정상상태·에필로그로 재작성하는 범용 소프트웨어 파이프라이닝(scf.for) (`modulo-scheduled-loop-pipelining`)

- 분류: `async-pipelining`
- 병목: `latency-bound`, `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [llvm/llvm-project](../../analyses/llvm__llvm-project.md)

- 근거: [mlir/lib/Dialect/SCF/Transforms/LoopPipelining.cpp · LoopPipelinerInternal (verifySchedule, emitPrologue, createKernel, emitEpilogue)](https://github.com/llvm/llvm-project/blob/8368520b5b593d7da8c08a5d73d66d7e53c3c576/mlir/lib/Dialect/SCF/Transforms/LoopPipelining.cpp)
- 학습에 쓰는 법: 루프 기반 시뮬 커널에서 다음 스텝 데이터 적재를 현재 계산과 겹치도록 단계 배정
- 함정: 스케줄(어떤 연산이 몇 단계)은 호출자가 줘야 함 — Triton·IREE 는 적재를 앞 단계, MMA 를 뒤 단계로
- 함정: 반복 수가 단계 수보다 적으면 에필로그 술어 처리 필요

```
/// Compute unrolled cycles of each op (consumer) and verify that each op is
/// scheduled after its operands (producers) while adjusting for the distance
/// between producer and consumer.
```

