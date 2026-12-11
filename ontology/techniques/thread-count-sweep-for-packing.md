# 작은 모델은 스레드 1–32 스윕으로 스텝 시간을 재 노드당 여러 런을 채우는 CPU 수 결정 (`thread-count-sweep-for-packing`)

- 분류: `cpu-parallel`
- 병목: `load-imbalance`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [clementdumeril/WingJEPA](../../analyses/clementdumeril__WingJEPA.md)

- 근거: [archive/ultrastick/cluster/bench_threads.sbatch · for th in 1 2 4 8 16 32](https://github.com/clementdumeril/WingJEPA/blob/7a9cce253e5ba1fa8e6eb792a4878aa6e285c7b1/archive/ultrastick/cluster/bench_threads.sbatch)
- 학습에 쓰는 법: 작은 정책망·세계모델은 스레드를 늘리기보다 실험 여러 개를 노드에 나눠 넣는 편이 처리량이 높은지 먼저 잰다.
- 함정: OMP_NUM_THREADS 와 torch.set_num_threads 를 함께 맞춰야 함

```
# The models are small (22k parameters), so extra threads may not help; the answer sets how many
# CPUs each run should request, so that nodes are filled with several runs instead of one run
# idling on many cores.
```

