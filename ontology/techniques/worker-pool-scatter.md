# 워커 풀에 모델 push·훈련집합 scatter 후 병렬 평가 (`worker-pool-scatter`)

- 분류: `cpu-parallel`
- 병목: `communication`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [pymor/pymor](../../analyses/pymor__pymor.md)

- 근거: [src/pymor/algorithms/greedy.py · RBSurrogate.evaluate](https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/algorithms/greedy.py), [src/pymor/parallel/mpi.py · MPIPool](https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/parallel/mpi.py)
- 학습에 쓰는 법: 오차추정·고충실 해 계산을 MPI/ipyparallel 풀로 나눈다.
- 함정: 큰 객체는 한 번만 push(RemoteObject)하고 반복마다 보내지 않는다

```
if pool:
    training_set = pool.scatter_list(training_set)
```

