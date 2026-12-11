# 학습 스텝의 순전파+역전파만 CUDA 그래프로 캡처, 클리핑·optimizer.step 은 그래프 밖 (`cuda-graph-capture`)

- 분류: `launch-sync`
- 병목: `host-sync`, `launch-overhead`, `python-overhead`
- 사용 저장소: 16개

다른 이름: AQLM 커널 호출 디코드를 CUDA Graph 로 녹화해 발사 비용 제거(README 3배) / CUDA Graph 트리 — 그래프 여러 개가 메모리 풀 하나를 공유, 그래프 브레이크 사이에도 재생 / GPU 환경이면 정책 forward + env step 의 지평선 전체를 CUDA Graph 하나로 녹화·재생 / wp.ScopedCapture 로 스텝 전체 녹화, capture_while/capture_if 조건 노드 / 디코드 순전파를 처음 호출 때 별도 스트림 워밍업 후 CUDA Graph 로 녹화, 이후 정적 입력 버퍼에 복사하고 재생 / 메가커널 런치 묶음을 CUgraph로 만들어 스텝마다 재생 / 수집기 정책을 torch.compile 또는 CudaGraphModule 로 래핑(정적 추론 배치) / 스텝 전체를 wp.ScopedCapture 로 녹화 후 capture_launch 로 재생 / 스텝 커널 묶음을 CUDA Graph로 녹화·재생, 바뀐 파라미터만 갱신 / 옵티마이저 스텝 전체를 CUDA Graph 로 캡처(lr 은 장치 텐서로 살아 있게) / 집합 통신 반복을 CUDA Graph 로 녹화해 실행 오버헤드 없는 순수 통신 시간 측정 / 충돌·제어·지표 포함 프레임 전체 캡처, 캡처 전 할당과 eager warm-up 1프레임 / 커널 실행 thunk 열을 커맨드 버퍼(CUDA Graph)로 변환해 재생 / 틱을 장치/호스트 단계 고리로 만들고 호스트 단계에서만 잘라 구간마다 CUDA Graph 1개 / 학습 스텝 정방향·역방향·옵티마이저·FP8 가중치 갱신을 shape 키별 CUDA Graph로 캡처·재생 / 학습 스텝의 순전파+역전파만 CUDA 그래프로 캡처, 클리핑·optimizer.step 은 그래프 밖

## 사례

### [Cornell-RelaxML/quip-sharp](../../analyses/Cornell-RelaxML__quip-sharp.md)

- 근거: [lib/utils/graph_wrapper.py · get_graph_wrapper](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/utils/graph_wrapper.py)
- 학습에 쓰는 법: 작은 정책망의 롤아웃 추론처럼 커널이 많고 짧으면 클래스 래퍼 하나로 그래프 재생
- 함정: 입력 모양이 바뀌면 그래프 재녹화 필요(정적 인자 가정)

```
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s): super(GraphWrapper, self).forward(*self.static_args, **self.static_kwargs)
self.graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(self.graph, stream=s): self.static_output = super(...).forward(...)
```

### [KellerJordan/modded-nanogpt](../../analyses/KellerJordan__modded-nanogpt.md)

- 근거: [track_1_short/perf/cuda_graphs/step_graphs.py · StepGraphs](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/perf/cuda_graphs/step_graphs.py)
- 효과: claim: 그래프들로 실행당 약 3.0 s 절약; source: track_1_short/perf/cuda_graphs/step_graphs.py; conditions: 'record #360'
- 학습에 쓰는 법: RL 업데이트·롤아웃처럼 작은 커널 수천 개를 내는 스텝은 그래프로 묶어 호스트 앞서가기.
- 함정: 캡처는 워밍업에서만, 두 번째 방문에 eager 손실과 비교하는 자기검사 후 seal().
- 함정: AccumulateGrad가 돌지 않으므로 p.grad를 직접 연결해야 한다.

### [NVIDIA/nccl-tests](../../analyses/NVIDIA__nccl-tests.md)

- 근거: [src/common.cu · cudaGraphLaunches (cudaGraphInstantiate / cudaGraphLaunch)](https://github.com/NVIDIA/nccl-tests/blob/826b3e67e00e479cba37196806a5e310bf1adb20/src/common.cu)
- 학습에 쓰는 법: 통신 커널도 그래프 캡처 가능함을 확인하고 학습 스텝 그래프에 넣는다

### [NVIDIA/warp](../../analyses/NVIDIA__warp.md)

- 근거: [warp/_src/context.py · capture_begin / capture_launch](https://github.com/NVIDIA/warp/blob/b23ce6a75ef9bd67f3aa95f1c259fbcc3e3ccfd8/warp/_src/context.py)
- 학습에 쓰는 법: 파이썬 step() 오버헤드를 그래프 재생 1번으로
- 함정: 캡처 중 메모리 할당·호스트 동기화 금지

### [PufferAI/PufferLib](../../analyses/PufferAI__PufferLib.md)

- 근거: [src/pufferl.cu · rollout_start (gpu_rollout_graph[slot], cudaStreamBeginCapture ... for t<H)](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/pufferl.cu), [src/pufferl.cu · pufferl_forward (CPU 환경은 스텝 하나의 정책 forward 만 그래프)](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/pufferl.cu)
- 학습에 쓰는 법: 정책과 GPU 시뮬이 모두 고정 형상이면 롤아웃 H 스텝 전체를 그래프 1회 실행으로 줄인다
- 함정: 첫 녹화 시간은 처리량 계산에서 제외(start_time += dt)
- 함정: 비동기 슬롯마다 포인터가 달라 그래프를 슬롯별로 따로 둠(train_cudagraph[2])

```
for (int t = 0; t < H; t++) {
    pufferl_forward_step(p, 0, t, stream);
    puf_step(p->vec->envs);
}
cudaStreamEndCapture(stream, &graph); cudaGraphInstantiate(&p->gpu_rollout_graph[slot], graph, 0);
```

### [PyFR/PyFR](../../analyses/PyFR__PyFR.md)

- 근거: [pyfr/backends/cuda/types.py · CUDAGraph.run](https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/backends/cuda/types.py)
- 학습에 쓰는 법: 학습 스텝의 커널 수십 개를 한 번 녹화하고 dt·시드만 노드 파라미터로 바꿔 재생
- 함정: dt 같은 스칼라 인자가 바뀌면 stale_kparams로 노드 파라미터만 교체(재녹화 X)
- 함정: MPI 요청은 그래프 안 이벤트 기록 노드로 의존성을 표현

```
for node, params in self.stale_kparams.items():
    self.exc_graph.set_kernel_node_params(node, params)
self.exc_graph.launch(stream)
```

### [Vahe1994/AQLM](../../analyses/Vahe1994__AQLM.md)

- 근거: [notebooks/aqlm_cuda_graph.ipynb · notebook](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/notebooks/aqlm_cuda_graph.ipynb)
- 효과: claim: 3x speedup; source: README.md; conditions: 노트북 예제
- 학습에 쓰는 법: 커스텀 연산이 많은 작은 배치 추론은 그래프 재생이 커널 개선보다 클 수 있다

### [breuerpeter/nexus](../../analyses/breuerpeter__nexus.md)

- 근거: [nexus_uav/_src/core/stages.py · build_ring / partition](https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/nexus_uav/_src/core/stages.py), [nexus_uav/_src/core/loop.py · wp.ScopedCapture / wp.capture_launch](https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/nexus_uav/_src/core/loop.py), [docs/design/execution.md · ## Capture](https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/docs/design/execution.md)
- 효과: claim: PID 1그래프 ~19x, PX4 lockstep ~3.7x vs 이전 CPU ~1.0x; source: docs/design/execution.md; conditions: RTX 5080, 참고치
- 학습에 쓰는 법: RL 스텝에서 정책 추론처럼 호스트를 거쳐야 하는 단계만 남기고 나머지 물리·센서·기록을 그래프로 묶어 launch 오버헤드를 없앤다
- 함정: 캡처 그래프는 같은 버퍼를 재생하므로 모든 버퍼를 캡처 전에 할당해야 한다
- 함정: 센서 노이즈가 그래프 안에서 고정되면 PX4가 멈춘 센서로 판단 → 그래프 안 장치 스텝 카운터로 재생마다 다른 노이즈

```
def partition(ring):  # 각 최대 장치 단계 연속 구간 = segment 1개
    for b in ring:
        if b.stage.kind == "host": ... segments.append(Segment("host", (b.stage,)))
        else: run.append(b.stage)
with wp.ScopedCapture() as cap:
    for st in seg.stages: st.run(tick)
graphs.append(cap.graph)
```

### [google-deepmind/mujoco_warp](../../analyses/google-deepmind__mujoco_warp.md)

- 근거: [mujoco_warp/_src/cli.py · unroll](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/cli.py)
- 학습에 쓰는 법: RL 스텝(물리+관측+보상)을 graph 하나로 녹화해 Python 런치 오버헤드 제거.
- 함정: 캡처 전 메모리 할당·eager warm-up 필요
- 함정: timestep·launch 차원이 바뀌면 재캡처

```
with wp.ScopedCapture() as capture:
  fn(*args)
...
wp.capture_launch(graph)
```

### [meco-group/campd](../../analyses/meco-group__campd.md)

- 근거: [src/campd/training/base.py · _TrainCUDAGraphManager._record_and_run](https://github.com/meco-group/campd/blob/ad0a3228791842e5d0dcb38d8fbfac78ff095e20/src/campd/training/base.py), [src/campd/training/base.py · _TrainCUDAGraphManager._replay_and_step](https://github.com/meco-group/campd/blob/ad0a3228791842e5d0dcb38d8fbfac78ff095e20/src/campd/training/base.py)
- 학습에 쓰는 법: 작은 정책·가치망 업데이트가 커널 런치에 묶일 때 fwd+bwd 만 그래프로 잡고 AMP 스케일러·클리핑·스텝은 밖에서 해 즉시 실행과 같은 결과를 유지한다.
- 함정: warmup_iters(기본 3) 동안은 사이드 스트림에서 즉시 실행으로 지연 초기화를 끝낸 뒤 캡처
- 함정: 캡처 직전 워밍업 기울기를 지워 캡처·재생 스텝만 진짜 스텝이 되게 함
- 함정: TorchJD 다목적 집계, Accelerate/DDP 와 함께 못 씀. 배치 크기·지점 수·상태 차원이 고정이어야 함(마지막 불완전 배치는 건너뜀)
- 함정: optimizer param_group 에 capturable=True 를 강제

```
with torch.cuda.graph(self._graph, stream=self._graph_stream):
    self.optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast(...):
        losses_g, _, info_g = self.objective.step(self.model, batch)
        total_g = self._sum_losses(losses_g)
    self.scaler.scale(total_g).backward()  # 또는 total_g.backward()
...
self._graph.replay(); self._maybe_clip_grad(...); self.optimizer.step()
```

### [microsoft/dion](../../analyses/microsoft__dion.md)

- 근거: [dion/cuda_graph.py · CudaGraphOptimizer](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/cuda_graph.py)
- 효과: claim: 샤딩 스텝의 호스트 디스패치(수십 ms, 수B 규모)를 그래프 1회 launch 로; source: dion/cuda_graph.py; conditions: 고정 형상, 호스트 동기화 없음
- 학습에 쓰는 법: 작은 행렬이 많은 모델의 옵티마이저 스텝 호스트 오버헤드를 제거. RL 의 작은 정책망 업데이트에도 같은 원리.
- 함정: lr 외 스칼라(weight_decay·beta 등)는 캡처 시 값이 박힘 — 스케줄 걸린 wd 는 텐서로 넘겨야(opt-in) 하며 안 하면 오류 없이 고정
- 함정: zero_grad(set_to_none=False) 필수 — .grad 버퍼 주소가 고정돼야 재생 가능
- 함정: warmup 중 grad 가 None 인 파라미터는 그래프에서 영구 제외 — 캡처 전 검사로 크게 실패시킴
- 함정: torch.compile 과 같이 쓰지 말 것(첫 스텝 수 분 컴파일), NCCL 을 잡은 그래프는 종료 전 release() 안 하면 destroy_process_group 이 멈춤

```
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph, capture_error_mode=self.capture_error_mode):
    self.inner.step()
graph.replay()   # 캡처 스텝도 실제 갱신되도록 즉시 1회 재생
```

### [newton-physics/newton](../../analyses/newton-physics__newton.md)

- 근거: [docs/guide/performance.rst · Reduce Python launch overhead / Capture a simulation frame](https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/docs/guide/performance.rst)
- 학습에 쓰는 법: RL 프레임(물리 하위스텝+충돌+보상)을 graph 하나로 캡처해 런치당 수 µs 의 파이썬 비용을 제거.
- 함정: warm-up 프레임이 시뮬을 진행시키므로 비교 시 감안하거나 초기 상태(솔버 이력 포함) 복원

```
self.simulate()  # warm-up
with wp.ScopedCapture(device=model.device) as capture:
    self.simulate()
self.graph = capture.graph
```

### [openxla/xla](../../analyses/openxla__xla.md)

- 근거: [xla/backends/gpu/runtime/command_buffer_conversion_pass.cc · CommandBufferConversionPass](https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/backends/gpu/runtime/command_buffer_conversion_pass.cc), [xla/backends/gpu/runtime/command_buffer_thunk.cc · CommandBufferThunk](https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/backends/gpu/runtime/command_buffer_thunk.cc)
- 학습에 쓰는 법: 작은 커널이 많은 JAX 스텝은 XLA 커맨드 버퍼 플래그로 발사 비용을 줄인다

### [pytorch/pytorch](../../analyses/pytorch__pytorch.md)

- 근거: [torch/_inductor/cudagraph_trees.py · module docstring / CUDAGraphTreeManager](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/cudagraph_trees.py)
- 학습에 쓰는 법: mode="reduce-overhead" 로 작은 정책망 추론·환경 스텝의 커널 발사 오버헤드를 지운다
- 함정: 재생 중엔 CPU 쪽 할당기 상태가 갱신되지 않음 — 새 그래프 녹화 전 풀 상태 체크포인트 복원 필요
- 함정: 그래프 출력 텐서를 다음 반복까지 붙잡으면 덮어쓰기 — clone 하거나 mark_step 필요

```
we support efficient execution of both A, B and A, B', using only max(mem(A, B), mem(A, B')).
... we track if any outputs of graph A are still live by the time graph B is run,
and make sure graph B doesn't clobber there memory when reusing the CUDA graphs pool.
```

### [pytorch/rl](../../analyses/pytorch__rl.md)

- 근거: [torchrl/collectors/_single.py · Collector.__init__ (compile_policy, cudagraph_policy)](https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/collectors/_single.py)
- 학습에 쓰는 법: 작은 정책 MLP 추론의 커널 런치 오버헤드를 그래프 재생으로 없앤다.
- 함정: CUDA Graph 는 고정 배치 크기 필요 - async-shm-static 은 정적 추론 배치 옵션과 함께
- 함정: 포크된 하위 프로세스에서 cuda.synchronize 직접 호출 금지(_cuda_sync_if_initialized)

```
cudagraph_policy (bool or Dict[str, Any], optional): if ``True``, the policy will be wrapped
    in :class:`~tensordict.nn.CudaGraphModule` with default kwargs.
```

### [shacklettbp/madrona](../../analyses/shacklettbp__madrona.md)

- 근거: [src/mw/cuda_exec.cpp · makeTaskGraphRunGraph (cuGraphAddKernelNode, cuGraphInstantiate)](https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/cuda_exec.cpp)
- 학습에 쓰는 법: Python에서 step() 한 번이 그래프 한 번 재생

