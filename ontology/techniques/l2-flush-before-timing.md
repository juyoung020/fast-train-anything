# 후보 커널 측정 전 장치 캐시를 무효화(invalidate_caches)해 L2 에 데이터가 남아 생기는 낙관적 측정 방지 (`l2-flush-before-timing`)

- 분류: `measurement`
- 병목: `cache-miss`, `measurement-error`
- 사용 저장소: 3개

다른 이름: 매 샘플 전에 L2 크기만큼 memset해 캐시를 비운 '콜드' 시간 측정 / 반복마다 L2 캐시 비우기 + 추정 시간 기반 warmup/반복 횟수 결정 + 분위수 보고 / 후보 커널 측정 전 장치 캐시를 무효화(invalidate_caches)해 L2 에 데이터가 남아 생기는 낙관적 측정 방지

## 사례

### [NVIDIA/nvbench](../../analyses/NVIDIA__nvbench.md)

- 근거: [nvbench/detail/l2flush.cuh · l2flush::flush](https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/l2flush.cuh), [nvbench/detail/measure_cold.cu · measure_cold_base](https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/measure_cold.cu)
- 학습에 쓰는 법: 환경 스텝·보상 커널 벤치에서 콜드/핫 둘 다 재서 실제 루프에 맞는 쪽을 쓴다
- 함정: L2보다 작은 입력을 반복 실행하면 L2 적중으로 대역폭이 HBM 한계를 넘는 것처럼 보임
- 함정: 실제 학습 루프에서 데이터가 L2에 남는 경우라면 핫 측정이 더 현실적

```
NVBENCH_CUDA_CALL(cudaDeviceGetAttribute(&m_l2_size, cudaDevAttrL2CacheSize, dev_id));
NVBENCH_CUDA_CALL(cudaMalloc(&buffer, static_cast<std::size_t>(m_l2_size)));
...
cudaMemsetAsync(m_l2_buffer, 0, static_cast<std::size_t>(m_l2_size), stream);
```

### [tinygrad/tinygrad](../../analyses/tinygrad__tinygrad.md)

- 근거: [tinygrad/codegen/opt/search.py · _time_program (clear_l2)](https://github.com/tinygrad/tinygrad/blob/2fd7d3f80f6e58c9a7c04510e8c499c2cb12305d/tinygrad/codegen/opt/search.py)
- 학습에 쓰는 법: 작은 버퍼 커널 비교 시 반복 측정의 L2 적중 효과를 지우고 비교
- 함정: 실제 학습 루프에서 입력이 L2 에 남는 경우라면 반대로 비관적 — 사용 상황에 맞춰 선택

```
tms, timer = [], time_call(call, var_vals, timeout=timeout, clear_l2=clear_l2)
if early_stop is not None and early_stop < min(tms): break
```

### [triton-lang/triton](../../analyses/triton-lang__triton.md)

- 근거: [python/triton/testing.py · do_bench / do_bench_cudagraph](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/triton/testing.py)
- 학습에 쓰는 법: 커널 A/B 비교는 L2 flush + 분위수(0.2,0.5,0.8)로, 짧은 커널은 CUDA Graph 반복으로 잰다
- 함정: L2 를 비우지 않으면 작은 입력에서 HBM 대역폭을 넘는 가짜 속도가 나옴
- 함정: 짧은 커널은 launch 비용이 섞이므로 do_bench_cudagraph(그래프에 n_repeat 회 펼침) 사용

```
estimate_ms = start_event.elapsed_time(end_event) / 5
n_warmup = max(1, int(warmup / estimate_ms)); n_repeat = max(1, int(rep / estimate_ms))
for i in range(n_repeat):
    runtime.driver.active.clear_cache(cache)   # we clear the L2 cache before each run
    start_event[i].record(); fn(); end_event[i].record()
```

