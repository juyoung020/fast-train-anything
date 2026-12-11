# google/highway

## 개요
구글이 만든 이식형 SIMD C++ 라이브러리(Chromium·Firefox·JPEG XL·gemma.cpp 사용). 같은 소스를 대상 ISA 별로 여러 번 컴파일하고 실행 시 고른다. `hwy/contrib` 의 dot·matvec·math·sort 는 레지스터·포트 수준 판단이 주석으로 남아 있어 교재로 좋다.

## 속도 주장
| 주장 | 출처 | 조건 |
|---|---|---|
| 흔히 5–10배 | README.md | 스칼라 대비, 조건 미상 |
| std::sort 의 약 10배 | hwy/contrib/sort/README.md | 2022-06, 큰 배열 |

## 기법
### 1. 대상별 다중 컴파일 + 런타임 디스패치 (`isa-feature-tiered-kernels`)
- 위치: `hwy/foreach_target.h`, `g3doc/impl_details.md`. 파일 맨 앞 "per-target include guard" 로 같은 헤더를 대상마다 재-include.
- 함정: 대상 속성 영역 밖 코드에서 SIMD 명령이 생기면 SIGILL.

### 2. 4 누산기 언롤 (`multi-accumulator-unroll`)
`hwy/contrib/dot/dot-inl.h` `Dot::Compute`:
```cpp
// 2 FMA ports * 4 cycle latency = up to 8 in-flight, but that is excessive
// for unaligned inputs (each unaligned pointer halves the throughput ...)
sum0 = MulAdd(a0, b0, sum0); sum1 = MulAdd(a1, b1, sum1); ...
```
- 포트 수 × 지연 = 동시 진행 FMA 수. 비정렬 로드는 로드 포트 2개를 쓰므로 4개에서 멈춤.
- 학습: 보상·관측 정규화 리덕션에 그대로.

### 3. 마스크/겹쳐 읽기 꼬리 (`masked-tail-handling`)
`FirstN(d, remaining)` 마스크, 또는 `i += remaining - N` 으로 마지막 벡터를 뒤로 당겨 겹쳐 읽고 앞부분을 마스크. `kPaddedToVector` 가정 플래그로 호출자가 패딩을 보장하면 꼬리 코드가 컴파일 단계에서 사라짐.

### 4. Estrin 다항식 (`estrin-polynomial`) — `hwy/contrib/math/math-inl.h`
### 5. 캐시 제어 (`software-prefetch-distance`, `cache-hint-loads-stores`) — `hwy/cache_control.h`
matvec 에선 "다음 1..3행 prefetch 는 이득 없음" 이라고 측정 결과를 남기고 생략했다. 순차 접근은 하드웨어 prefetcher 에 맡긴다.
### 6. VQSort (`simd-sorting-network`) — 레지스터 내 정렬망 + 벡터 분할.
### 7. 길이 무관 API (`portable-simd-wrapper`) — `Lanes(d)` 가 실행 시 값(SVE/RVV).

## 검증·측정
- `hwy/tests/*`: 모든 대상 × 모든 타입 반복 테스트. `g3doc/release_testing_process.md`.
- sort README: 장비·컴파일러·OS 명시, 짧은 실행은 커널 시간 잡음 경고.

## 반면교사
- 대상 밖 SIMD → SIGILL. 누산기 수를 무작정 늘리면 비정렬 로드에서 이득 없음.

## 출처
- https://github.com/google/highway/blob/0726824ed51f0703729a438b56a4d58a0337be3c/hwy/contrib/dot/dot-inl.h
- https://github.com/google/highway/blob/0726824ed51f0703729a438b56a4d58a0337be3c/hwy/contrib/matvec/matvec-inl.h
- https://github.com/google/highway/blob/0726824ed51f0703729a438b56a4d58a0337be3c/hwy/cache_control.h
- https://github.com/google/highway/blob/0726824ed51f0703729a438b56a4d58a0337be3c/hwy/contrib/math/math-inl.h
- https://github.com/google/highway/blob/0726824ed51f0703729a438b56a4d58a0337be3c/hwy/contrib/sort/README.md
