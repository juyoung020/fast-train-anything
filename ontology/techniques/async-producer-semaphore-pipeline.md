# 생산자 Func 을 별도 태스크로 떼어 세마포어로 소비자와 동기화(생산·소비 겹치기, 실패 전파는 태스크 시스템) (`async-producer-semaphore-pipeline`)

- 분류: `async-pipelining`
- 병목: `gpu-idle`, `latency-bound`
- 사용 저장소: 1개

## 사례

### [halide/Halide](../../analyses/halide__Halide.md)

- 근거: [src/AsyncProducers.cpp · GenerateProducerBody / InitializeSemaphores](https://github.com/halide/Halide/blob/5d95a5ab2fbb8187f44f2dc6d1a1a6b1a417d466/src/AsyncProducers.cpp)
- 학습에 쓰는 법: 데이터 디코딩·전처리 단계를 소비(학습) 단계와 세마포어 파이프라인으로 겹친다
- 함정: 중첩 fork 실패 전파는 미검증(주석) — 오류 시 교착 가능

```
// Lowers semaphore initialization from a call to
// "halide_make_semaphore" to an alloca followed by a call into the
// runtime to initialize. ... depends on all semaphore
// acquires happening as part of the halide_do_parallel_tasks logic,
```

