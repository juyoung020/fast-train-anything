# Function.map(n, openmp/thread) — 복제 i 마다 arg/res/iw/w 를 i*sz 로 분할, 메모리 객체 미리 체크아웃해 락 없이 병렬 (`map-replica-workspace-partition`)

- 분류: `cpu-parallel`
- 병목: `load-imbalance`, `lock-contention`
- 사용 저장소: 1개

다른 이름: Function.map(n, openmp|thread) — 복제 i 마다 arg/res/iw/w 를 i*sz 로 분할, 메모리 객체 미리 체크아웃해 락 없이 병렬

## 사례

### [casadi/casadi](../../analyses/casadi__casadi.md)

- 근거: [casadi/core/map.cpp · OmpMap::eval (#pragma omp parallel for reduction(||:flag), scoped_checkout ind[i]), OmpMap::init (alloc_w(f_.sz_w()*n_)), ThreadMap::eval / ThreadsWork](https://github.com/casadi/casadi/blob/5bc2c4b99eb5253c74c45b10a0943359143ab867/casadi/core/map.cpp)
- 학습에 쓰는 법: 환경 N 개 동역학을 한 함수로 묶어 평가할 때 복제별 작업 공간을 미리 나눠 스레드 간 공유 상태·락을 없앤다.
- 함정: WITH_OPENMP / CASADI_WITH_THREAD 없이 빌드하면 경고 후 직렬로 떨어짐
- 함정: 작업 배열이 n 배로 커짐

```
std::vector< scoped_checkout<Function> > ind; ind.reserve(n_);
for (casadi_int i=0; i<n_; ++i) ind.emplace_back(f_);
#pragma omp parallel for reduction(||:flag)
... f_(arg1, res1, iw + i*sz_iw, w + i*sz_w, ind[i])
```

