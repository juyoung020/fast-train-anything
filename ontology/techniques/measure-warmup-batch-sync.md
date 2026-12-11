# 컴파일 시간 따로 출력 후 block_until_ready 를 건 timeit.repeat 로 측정 (`measure-warmup-batch-sync`)

- 분류: `measurement`
- 병목: `host-sync`, `measurement-error`
- 사용 저장소: 21개

다른 이름: 1스텝+sync로 CUDA 초기화를 먼저 끝낸 뒤 20초 워밍업, 5초 기록, 앞뒤 sync / CUDA 이벤트로 학습 구간만 측정, 평가·로깅은 타이머 밖 / Profiler 가 torch 동기화 후 시간·NVML GPU 메모리를 함께 기록하고 CSV 행을 갱신 / asv 벤치(짧은 함수·순방향·역방향·RNN·메모리 분리) / tinybench warmup + 고정 반복 / warm-up 10회 후 100회 묶음 앞뒤에만 synchronize / warm-up 1회 제외, 여러 번 중 최선, 기록 일회성 비용 따로 / warm-up 반복 제외 후 iters x agg_iters 를 한 번에 재고 랭크 간 평균 / 비동기 GPU는 워밍업 후 CUDA 이벤트·cupyx benchmark로, 커널 시간과 전체 지연을 둘 다 보고 / 워밍업 N회 후 cudaEvent로 반복 구간 전체를 재고 평균 / 워밍업 후 block_until_ready 로 측정 / 워밍업 후 ≥3 s, synchronize 경계, 재트림 시간 제외, 두 번 중 좋은 값 / 워밍업 후 여러 번 재고 중앙값, cuda.synchronize 포함 / 워밍업 후 측정, 반복마다 block_until_ready, 최대/최소 10배 넘으면 JIT 경고 / 워밍업+그래프 1회 재생 → sync → 배치 → sync, 내부 호스트 타이머 금지, 시작/정상 상태 분리, frames×worlds/s / 잔차·JVP·전처리 설정·적용·Newton 스텝을 각각 컴파일 후 block_until_ready 로 측정, ns/cell 출력 / 짧은 tspan 으로 컴파일 워밍업 후 측정, GPU 타이머는 구간 끝 동기화 / 처음 250 제어 스텝(지연 컴파일·안정화) 제외한 steady RTF + 1000틱 창 분산 / 첫 실행(컴파일 포함)과 반복 실행을 분리 기록, block_until_ready, 총 시간 상한 / 측정 기본값 — 워밍업 시간·최소 지속시간·전송 제외·프로파일 실행 분리(층별 프로파일링이 본 측정을 오염하지 않게) / 컴파일 시간 따로 출력 후 block_until_ready 를 건 timeit.repeat 로 측정

## 사례

### [ECLIPSE-AI4Science/gradsolve](../../analyses/ECLIPSE-AI4Science__gradsolve.md)

- 근거: [benchmarks/README.md · one untimed warm-up, best of several timed calls](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/benchmarks/README.md)
- 학습에 쓰는 법: jit 컴파일 시간을 빼고, 일회성 셋업과 반복 비용을 분리 보고한다.

### [Genesis-Embodied-AI/Genesis](../../analyses/Genesis-Embodied-AI__Genesis.md)

- 근거: [tests/benchmarks/test_rigid.py · run_benchmark](https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/tests/benchmarks/test_rigid.py)
- 효과: claim: 이 처리 전에는 g1_fall 에서 50% 넘는 가짜 runtime_fps 회귀가 간헐적으로 보였다; source: tests/benchmarks/test_rigid.py; conditions: 클러스터 벤치
- 학습에 쓰는 법: 학습 처리량 측정 시 콜드스타트(첫 5초 느린 스텝)를 워밍업에 흡수

```
step_fn(); qd.sync()      # 지연 모듈 로드·SASS JIT 를 워밍업 시간 밖으로
... elif time_elapsed > meta.duration_warmup: qd.sync(); time_start = time.time()
runtime_fps = int(num_steps * max(n_envs, 1) / time_elapsed)
```

### [HIPS/autograd](../../analyses/HIPS__autograd.md)

- 근거: [benchmarks/bench_core.py · time_short_forward_pass / time_short_backward_pass](https://github.com/HIPS/autograd/blob/0d32db035f6f35d10030299379259d4316644d04/benchmarks/bench_core.py), [benchmarks/bench_mem.py · module](https://github.com/HIPS/autograd/blob/0d32db035f6f35d10030299379259d4316644d04/benchmarks/bench_mem.py)
- 학습에 쓰는 법: 추적(순방향)과 역전파 오버헤드를 따로 측정해 어디가 느린지 본다.
- 함정: MASTER_BRANCH 분기로 옛 API 와 새 API 둘 다 잰다

### [K-Dense-AI/scientific-agent-skills](../../analyses/K-Dense-AI__scientific-agent-skills.md)

- 근거: [skills/optimize-for-gpu/SKILL.md · 6. Benchmark GPU code correctly](https://github.com/K-Dense-AI/scientific-agent-skills/blob/06ce43d059369d7e1d7c3dad9f9df57c120f9368/skills/optimize-for-gpu/SKILL.md)
- 학습에 쓰는 법: 학습 스텝 벤치는 워밍업·동기화·피크 메모리를 함께 기록
- 함정: 메모리 풀이 잡은 메모리를 누수로 오인하지 말 것(nvidia-smi)

```
GPU work is asynchronous, so a CPU timer around an unsynchronized call measures enqueue time.
print(benchmark(gpu_function, (arg1, arg2), n_warmup=10, n_repeat=100))
```

### [KellerJordan/cifar10-airbench](../../analyses/KellerJordan__cifar10-airbench.md)

- 근거: [airbench94_muon.py · main (start_timer / stop_timer)](https://github.com/KellerJordan/cifar10-airbench/blob/4c1b6d1e3889b037efadcfd5c0ea65b246592362/airbench94_muon.py)
- 학습에 쓰는 법: 학습 시간과 평가·로그 시간을 분리 보고.

```
def stop_timer():
    ender.record(); torch.cuda.synchronize()
    time_seconds += 1e-3 * starter.elapsed_time(ender)
```

### [NVIDIA/TensorRT](../../analyses/NVIDIA__TensorRT.md)

- 근거: [samples/trtexecCommon/sampleOptions.cpp · --warmUp / --duration / --includeDataTransfers / --separateProfileRun](https://github.com/NVIDIA/TensorRT/blob/249202464db09fcc17661af1c51a7f9c282e94cd/samples/trtexecCommon/sampleOptions.cpp)
- 학습에 쓰는 법: 커널·모델 속도는 전송 제외·그래프·워밍업 후로, 학습 처리량은 별도로 종단 간 측정
- 함정: 전송 제외 수치는 실제 파이프라인 지연보다 작다 — 종단 간 지연은 --includeDataTransfers 로 따로

```
// Data transfers are now disabled by default (--noDataTransfers behavior).
sample::gLogWarning << "--separateProfileRun is deprecated. Separate profile run is now always enabled. "
```

### [NVIDIA/nccl-tests](../../analyses/NVIDIA__nccl-tests.md)

- 근거: [src/common.cu · BenchTime (warmup_iters, iters, agg_iters)](https://github.com/NVIDIA/nccl-tests/blob/826b3e67e00e479cba37196806a5e310bf1adb20/src/common.cu)
- 학습에 쓰는 법: 통신 벤치는 warm-up 을 버리고 여러 번 묶어 잰 뒤 랭크 평균을 쓴다
- 함정: 기본 warmup_iters=1, iters=20 — 작은 메시지는 더 늘려야 잡음이 줄어듦

```
for (int iter = 0; iter < warmup_iters; iter++) ...
for (int iter = 0; iter < iters; iter++) {
  if (agg_iters>1) NCCLCHECK(ncclGroupStart());
  for (int aiter = 0; aiter < agg_iters; aiter++) startColl(...);
  if (agg_iters>1) NCCLCHECK(ncclGroupEnd());
double deltaSec = tim.elapsed()/(iters*agg_iters);
TESTCHECK(Allreduce(args, &deltaSec, average));
```

### [astroautomata/SymTorch](../../analyses/astroautomata__SymTorch.md)

- 근거: [case_studies/pinn_demo/pinn_timing.py · time_forward_pass](https://github.com/astroautomata/SymTorch/blob/c0a7477cdfb01056fa8833bdf2b04c4ecf7ab1c8/case_studies/pinn_demo/pinn_timing.py)
- 학습에 쓰는 법: 추론 경로 비교 시 동일 방식.
- 함정: benchmarking/benchmark_symbolicmodel.py 는 반대로 매 반복마다 cuda.synchronize 를 부른다.

### [breuerpeter/nexus](../../analyses/breuerpeter__nexus.md)

- 근거: [nexus_uav/_src/core/loop.py · _record_rtf](https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/nexus_uav/_src/core/loop.py), [docs/reference/benchmarking.md · ## What CI measures](https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/docs/reference/benchmarking.md)
- 학습에 쓰는 법: 환경 처리량은 JIT/컴파일 구간을 뺀 steady 값과 창별 min/avg/max/σ로 보고한다
- 함정: 전체 실행 벽시계는 속도 지표로 쓰지 않는다(문서 명시)

### [dunnolab/xland-minigrid](../../analyses/dunnolab__xland-minigrid.md)

- 근거: [scripts/benchmark_xland.py · timeit_benchmark](https://github.com/dunnolab/xland-minigrid/blob/0d306d1414dcb6e451358d94e7d9a91879462ee1/scripts/benchmark_xland.py)
- 학습에 쓰는 법: JAX 환경 처리량은 첫 호출(컴파일)을 빼고, 결과에 block_until_ready 를 걸어 비동기 디스패치를 기다린 뒤 잰다

```
benchmark_fn().state.grid.block_until_ready()
print(f"Compilation time: {time.time() - t}")
times = timeit.repeat(lambda: benchmark_fn().state.grid.block_until_ready(), ...)
```

### [giovannicatalani/jax-rans](../../analyses/giovannicatalani__jax-rans.md)

- 근거: [scripts/benchmark.py · benchmark (block_until_ready, --batches)](https://github.com/giovannicatalani/jax-rans/blob/f3e67e8042f6993f1f1fccf4c7dc5b788c7f97c9/scripts/benchmark.py)
- 학습에 쓰는 법: 스텝 구성요소별로 컴파일 제외·동기화 포함 시간과 개체당 시간(ns/env)을 낸다.

### [haosulab/ManiSkill](../../analyses/haosulab__ManiSkill.md)

- 근거: [mani_skill/examples/benchmarking/profiling.py · Profiler](https://github.com/haosulab/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/examples/benchmarking/profiling.py)
- 학습에 쓰는 법: 처리량과 GPU 메모리를 같이 보고(리플레이 버퍼 여유 판단)

### [juyoung020/jsbsim-f16-cuda](../../analyses/juyoung020__jsbsim-f16-cuda.md)

- 근거: [examples/bench.py · rate](https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/examples/bench.py), [docs/benchmarks.md · Conditions](https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/docs/benchmarks.md)
- 학습에 쓰는 법: 시뮬 처리량은 고정 단위(aircraft-frames/s)·워밍업 제외·동기화 경계로 재고, 리셋 같은 비정상 작업은 별도로 뺀다.
- 함정: CPU JSBSim 다중 프로세스는 barrier 로 동시에 시작해야 공정

### [kyegomez/OpenMythos](../../analyses/kyegomez__OpenMythos.md)

- 근거: [tests/bench_vs_transformer.py · time_fn](https://github.com/kyegomez/OpenMythos/blob/155430a88d2a98322fc4c79b2a067792c3c9579a/tests/bench_vs_transformer.py)
- 학습에 쓰는 법: GPU 학습 스텝 측정 기본형.
- 함정: 실제 호출은 warmup=1, trials=3 으로 적음

```
def time_fn(fn, device, warmup: int = 2, trials: int = 5) -> float:
    """Returns median wall-clock seconds over `trials` after `warmup` runs."""
```

### [learnsyslab/crazyflow](../../analyses/learnsyslab__crazyflow.md)

- 근거: [benchmark/main.py · analyze_timings / profile_step](https://github.com/learnsyslab/crazyflow/blob/e9d5f32243830e0c4d779fca11ee0e3051765486/benchmark/main.py)
- 학습에 쓰는 법: 벤치에서 컴파일 혼입을 시간 분산으로 자동 감지.
- 함정: 반복마다 동기화하므로 비동기 디스패치 이득은 측정에서 빠짐

```
if tmax / tmin > 10:
    print("Warning: Fn time varies by more than 10x. Is JIT compiling during the benchmark?")
fps = n_frames / total_time
```

### [leimao/CUDA-GEMM-Optimization](../../analyses/leimao__CUDA-GEMM-Optimization.md)

- 근거: [include/profile_utils.cuh · measure_performance (num_warmups, num_repeats)](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/include/profile_utils.cuh)
- 학습에 쓰는 법: 스텝 시간 측정 기본형

```
for (size_t i{0}; i < num_warmups; ++i) bound_function(stream);
CHECK_CUDA_ERROR(cudaEventRecord(start, stream));
for (size_t i{0}; i < num_repeats; ++i) bound_function(stream);
CHECK_CUDA_ERROR(cudaEventRecord(stop, stream));
```

### [newton-physics/newton](../../analyses/newton-physics__newton.md)

- 근거: [docs/guide/performance.rst · Time the workload](https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/docs/guide/performance.rst)
- 학습에 쓰는 법: 처리량 측정 표준 절차
- 함정: 예제의 --benchmark 는 매 프레임 sync 라 직접 비교 불가(문서 명시)

### [pnkraemer/probdiffeq](../../analyses/pnkraemer__probdiffeq.md)

- 근거: [probdiffeq/util/benchmark_util.py · workprec (work_first_run, num_timing_calls, time_max_sec)](https://github.com/pnkraemer/probdiffeq/blob/95113e29514a430c53dbb4c7dd66633b1fcaef66/probdiffeq/util/benchmark_util.py)
- 학습에 쓰는 법: jit 기반 학습 스텝 측정 시 컴파일 시간 분리 + 비동기 디스패치 동기화

### [tayalmanan28/MuJoCo-Tutorial](../../analyses/tayalmanan28__MuJoCo-Tutorial.md)

- 근거: [tutorial/07_mjx.ipynb · mjx_data.qpos.block_until_ready()  # wait for GPU](https://github.com/tayalmanan28/MuJoCo-Tutorial/blob/7cb080d2e68194576275880c825a4cea79b426e7/tutorial/07_mjx.ipynb)
- 학습에 쓰는 법: 비동기 JAX 실행 시간 측정 시 첫 컴파일 제외 + 끝에서 동기화

### [toeverything/AFFiNE](../../analyses/toeverything__AFFiNE.md)

- 근거: [packages/backend/native/benchmark/index.js · new Bench({ iterations: 100, warmup: true })](https://github.com/toeverything/AFFiNE/blob/6de1c7336e00f563cd35607ba5f213035ed6bda2/packages/backend/native/benchmark/index.js)
- 학습에 쓰는 법: JIT 언어 벤치는 워밍업을 반드시 뺀다.

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- 근거: [benchmark/CUDA/run.jl · tspan = (0.0, 1e-14) warm-up](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/benchmark/CUDA/run.jl), [docs/src/heterogeneous.md · Timings on GPUs — synchronizes the GPU at the end of timed sections](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/docs/src/heterogeneous.md)
- 학습에 쓰는 법: 프로파일 구간 동기화는 측정 빌드에서만, 본 학습에선 끔
- 함정: 운영 실행에선 타이머 동기화가 오버헤드 — disable_timer! 로 끄기

