# 태스크 스케줄러를 우회하는 경량 스레드(Polyester @batch) + 1스레드면 직렬 (`low-overhead-thread-pool`)

- 분류: `cpu-parallel`
- 병목: `launch-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- 근거: [src/auxiliary/auxiliary.jl · macro threaded](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/auxiliary/auxiliary.jl)
- 학습에 쓰는 법: CPU 환경 병렬은 스텝마다 태스크를 만드는 기본 스케줄러 대신 고정 스레드 풀(배치) + 1스레드 직렬 분기
- 함정: PtrArray 래핑을 Threads.@threads 와 섞으면 RHS 일부가 무작위로 정확히 5초 걸리는 Heisenbug(dg.jl wrap_array 주석)

```
expr = @static if _PREFERENCE_THREADING === :polyester
    quote $Trixi.@batch $(expr) end
elseif ... :static
    if $Threads.nthreads() == 1  $(expr)
    else $Threads.@threads :static $(expr) end
```

