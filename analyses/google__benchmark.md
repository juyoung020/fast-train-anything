# google/benchmark

## 개요
C++ 마이크로벤치 표준 라이브러리. 반복 수 자동 결정, 최적화 장벽, 반복 통계, BigO 맞춤, 하드웨어 카운터, 잡음 경고.

## 기법
- `optimization-barrier-asm`: `asm volatile("" : "+r,m"(value) : : "memory")` — 값이 레지스터나 메모리에 실제로 있어야 한다고 컴파일러에 알려 결과 제거를 막음. ClobberMemory는 메모리 클로버만. 어셈블리 생성 품질을 FileCheck 테스트로 고정.
- `adaptive-iteration-count`: `multiplier = min_time*1.4/seconds`, 직전 실행이 min_time의 10% 미만이면 10배. 실시간이 min_time의 5배를 넘으면(CPU 시간 모드) 중단.
- `complexity-fit-bigo`: `MinimalLeastSq`로 복잡도 곡선 계수·RMS.
- `perf-event-counter-groups`: PMU·CPU별 그룹 리더.
- `noise-source-warnings`: scaling_governor 검사, `MaybeReenterWithoutASLR`, SMT/터보 주의.
- `repetition-aggregate-stats`: mean/median/stddev/cv.

## 반면교사
결과 미사용 루프 → 0 ns 벤치.

## 출처
- https://github.com/google/benchmark/blob/7440d55e581abea0a69bc29967df8b0dd9a66b97/include/benchmark/utils.h
- https://github.com/google/benchmark/blob/7440d55e581abea0a69bc29967df8b0dd9a66b97/src/benchmark_runner.cc
- https://github.com/google/benchmark/blob/7440d55e581abea0a69bc29967df8b0dd9a66b97/src/complexity.cc
- https://github.com/google/benchmark/blob/7440d55e581abea0a69bc29967df8b0dd9a66b97/docs/reducing_variance.md
