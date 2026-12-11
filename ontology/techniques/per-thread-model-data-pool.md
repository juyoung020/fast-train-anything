# 스레드마다 Model/Data 사본을 둔 풀 + OpenMP static 배치 분배 (`per-thread-model-data-pool`)

- 분류: `cpu-parallel`
- 병목: `load-imbalance`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [stack-of-tasks/pinocchio](../../analyses/stack-of-tasks__pinocchio.md)

- 근거: [include/pinocchio/src/algorithm/parallel/aba.hxx · abaInParallel](https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/src/algorithm/parallel/aba.hxx), [include/pinocchio/multibody/pool.hpp · ModelPoolTpl](https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/multibody/pool.hpp)
- 학습에 쓰는 법: CPU 병렬 환경 배치(q·v·tau를 열로 묶은 행렬)에서 스레드 로컬 작업공간을 미리 만들어 두면 공유 상태 경합 없이 배치 스텝을 돈다
- 함정: num_threads가 풀 크기보다 크면 오류(체크 있음)
- 함정: 작업량이 개체마다 다르면 static 스케줄이 불균형을 만든다

```
#pragma omp parallel for schedule(static) // same computational cost for all threads
for (i = 0; i < batch_size; i++) {
  const int thread_id = omp_get_thread_num();
  Data & data = datas[(size_t)thread_id];
  res.col(i) = aba(model, data, q.col(i), v.col(i), tau.col(i), Convention::WORLD); }
```

