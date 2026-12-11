# 최솟값·최댓값 리덕션은 omp atomic compare(지원 시), 아니면 critical로 대체 (`atomic-compare-minmax`)

- 분류: `thread-sync-reduction`
- 병목: `lock-contention`
- 사용 저장소: 1개

## 사례

### [su2code/SU2](../../analyses/su2code__SU2.md)

- 근거: [Common/include/parallelization/omp_structure.hpp · atomicMax / atomicMin / atomicAdd](https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/Common/include/parallelization/omp_structure.hpp)
- 학습에 쓰는 법: 스레드별 국소값을 계산한 뒤 공유 변수 갱신은 한 번만 atomic compare로 하면 critical 구간 경합이 준다
- 함정: nvcc 호스트 패스가 atomic compare 절을 떨어뜨려 CUDA 컴파일 단위에서는 critical 폴백
- 함정: AD 타입(비산술형)은 critical로만 가능

```
template <class T, su2enable_if<std::is_arithmetic<T>::value> = 0>
inline void atomicMax(const T& local, T& shared) {
#pragma omp atomic compare
  shared = shared < local ? local : shared; }
```

