# 모델 평가만 MPI scatter/allgather (`mpi-scatter-model-eval`)

- 분류: `cpu-parallel`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [nasa/SMCPy](../../analyses/nasa__SMCPy.md)

- 근거: [smcpy/mcmc/parallel_vector_mcmc.py · ParallelVectorMCMC.model_wrapper](https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/mcmc/parallel_vector_mcmc.py)
- 학습에 쓰는 법: 샘플러 로직은 단일 프로세스로 두고 비싼 시뮬 호출만 rank 로 나누는 최소 침습 병렬화
- 함정: 난수·제안은 rank 0만(rank_zero_output_only) — 나머지 rank는 결과를 브로드캐스트로 받음, 매 스텝 통신

```
partitioned_inputs = np.array_split(inputs, self._size)
scattered_inputs = self._comm.scatter(partitioned_inputs, root=0)
...
gathered_outputs = self._comm.allgather(scattered_outputs)
```

