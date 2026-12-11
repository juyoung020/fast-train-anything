# 빈 인라인 asm에 값을 입력/입출력 피연산자로 걸어 컴파일러의 결과 제거·상수 전파를 막음 (`optimization-barrier-asm`)

- 분류: `measurement`
- 병목: `measurement-error`
- 사용 저장소: 2개

다른 이름: std::hint::black_box로 결과 제거 방지 / 빈 인라인 asm에 값을 입력/입출력 피연산자로 걸어 컴파일러의 결과 제거·상수 전파를 막음

## 사례

### [bheisler/criterion.rs](../../analyses/bheisler__criterion.rs.md)

- 근거: [src/bencher.rs · black_box(routine())](https://github.com/bheisler/criterion.rs/blob/3dbc6c618acb48885066422d81d50729aa17b2b7/src/bencher.rs)
- 학습에 쓰는 법: Rust 커널 벤치에서 결과를 black_box로 감싼다

### [google/benchmark](../../analyses/google__benchmark.md)

- 근거: [include/benchmark/utils.h · DoNotOptimize, ClobberMemory](https://github.com/google/benchmark/blob/7440d55e581abea0a69bc29967df8b0dd9a66b97/include/benchmark/utils.h)
- 학습에 쓰는 법: SIMD 보상·관측 함수 벤치에서 결과를 버리면 통째로 사라지므로 반드시 장벽을 건다
- 함정: "memory" 클로버는 모든 메모리를 다시 읽게 해 측정 대상 자체를 느리게 할 수 있음
- 함정: const 참조판은 폐기 예정(값을 레지스터에 고정 못 함)
- 함정: 생성 어셈블리가 의도대로인지 FileCheck 기반 어셈블리 테스트로 검증(docs/AssemblyTests.md)

```
inline BENCHMARK_ALWAYS_INLINE void DoNotOptimize(Tp& value) {
#if defined(__clang__)
  asm volatile("" : "+r,m"(value) : : "memory");
#else
  asm volatile("" : "+m,r"(value) : : "memory");
#endif }
```

