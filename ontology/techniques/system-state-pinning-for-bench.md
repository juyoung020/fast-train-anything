# 실행마다 페이지 캐시 비우기·GPU 클록 고정·토폴로지 기록 후 NEXP회 반복 (`system-state-pinning-for-bench`)

- 분류: `measurement`
- 병목: `measurement-error`
- 사용 저장소: 1개

## 사례

### [mlcommons/training_results_v6.0](../../analyses/mlcommons__training_results_v6.0.md)

- 근거: [NVIDIA/benchmarks/llama2_70b_lora/implementations/nemo/run.sub · DROPCACHE_CMD, nvidia-smi -lgc, boost-slider --vboost, NEXP loop](https://github.com/mlcommons/training_results_v6.0/blob/eabf23a07b2a0c60a289ff871dc3a46fff0d0421/NVIDIA/benchmarks/llama2_70b_lora/implementations/nemo/run.sub)
- 학습에 쓰는 법: 학습 속도 A/B는 캐시·클록 상태를 같게 만들고 여러 번 반복
- 함정: 캐시를 안 비우면 두 번째 실행부터 데이터 로딩이 빨라져 비교가 왜곡

```
: "${DROPCACHE_CMD:="sudo /sbin/sysctl vm.drop_caches=3"}"
srun ... nvidia-smi topo -m
srun --ntasks-per-node=1 bash -c "sudo nvidia-smi -lgc ${GPC_CLK}"
for _experiment_index in $(seq 1 "${NEXP}"); do
```

