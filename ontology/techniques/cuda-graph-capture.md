# 학습 스텝의 순전파+역전파만 CUDA 그래프로 캡처, 클리핑·optimizer.step 은 그래프 밖 (`cuda-graph-capture`)

- 분류: `launch-sync`
- 병목: `gpu-idle`, `host-sync`, `launch-overhead`, `python-overhead`
- 사용 저장소: 27개

다른 이름: AQLM 커널 호출 디코드를 CUDA Graph 로 녹화해 발사 비용 제거(README 3배) / CUDA Graph 모드에선 더미 최대 크기로 타일·버퍼 상한을 고정하고 plan 만 재실행(그래프 재녹화 없음) / CUDA Graph 트리 — 그래프 여러 개가 메모리 풀 하나를 공유, 그래프 브레이크 사이에도 재생 / GPU 환경이면 정책 forward + env step 의 지평선 전체를 CUDA Graph 하나로 녹화·재생 / MoE 부분 CUDA 그래프 — 정적 부분만 캡처, dispatch~combine 은 밖에 / StaticCaptureTraining — 11회 워밍업(사이드 스트림) 후 forward+backward+AMP 를 torch.cuda.graph 로 녹화·재생 / TinyJit — 첫 호출은 일반 실행, 두 번째 호출에서 커널 열을 캡처, 이후는 캡처된 선형 열을 입력 버퍼만 바꿔 재생(장치 그래프로 묶음) / cuda_graph_impl/cuda_graph_scope로 정적 shape 학습 스텝 그래프 캡처(고정 길이 패킹 필요, 정적 버퍼 수 GB 추가) / mjw.step·forward·reset_data·set_const 를 각각 graph 로 캡처해 재생, 모델 변경 시 콜백으로 graph 무효화 / wp.ScopedCapture 로 스텝 전체 녹화, capture_while/capture_if 조건 노드 / 고정된 커널 시퀀스(ILU 스윕×색)를 스트림 캡처, 재호출 시 cudaGraphExecUpdate로 인자만 갱신 / 디코드 순전파를 처음 호출 때 별도 스트림 워밍업 후 CUDA Graph 로 녹화, 이후 정적 입력 버퍼에 복사하고 재생 / 메가커널 런치 묶음을 CUgraph로 만들어 스텝마다 재생 / 상수 모양 내부 할당만 쓰고 제어 흐름 없는 정적 구간을 찾아 CUDA Graph 캡처 함수로 재작성 / 스텝 전체를 wp.ScopedCapture 로 녹화해 capture_launch 로 재생 / 스텝 커널 묶음을 CUDA Graph로 녹화·재생, 바뀐 파라미터만 갱신 / 스트림 캡처·명시적 노드 구성으로 커널 묶음을 그래프로 한 번에 실행 / 실행 계획에서 CUDA 그래프를 직접 생성하고 포인터만 update_cuda_graph 로 바꿔 재사용 / 엔진 실행(enqueueV3)을 CUDA Graph 로 캡처해 재생(trtexec 기본 켜짐) / 옵티마이저 스텝 전체를 CUDA Graph 로 캡처(lr 은 장치 텐서로 살아 있게) / 인자 설명자(모양·dtype·장치)를 키로 CUDA Graph 를 캐시하고 정적 입력 버퍼에 복사 후 재생하는 변환 / 전체 이터레이션 CUDA Graph(FullCudaGraphWrapper) / 집합 통신 반복을 CUDA Graph 로 녹화해 실행 오버헤드 없는 순수 통신 시간 측정 / 커널 실행 thunk 열을 커맨드 버퍼(CUDA Graph)로 변환해 재생 / 틱을 장치/호스트 단계 고리로 만들고 호스트 단계에서만 잘라 구간마다 CUDA Graph 1개 / 학습 스텝 정방향·역방향·옵티마이저·FP8 가중치 갱신을 shape 키별 CUDA Graph로 캡처·재생 / 학습 스텝의 순전파+역전파만 CUDA 그래프로 캡처, 클리핑·optimizer.step 은 그래프 밖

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

### [Lightning-AI/lightning-thunder](../../analyses/Lightning-AI__lightning-thunder.md)

- 근거: [thunder/transforms/cudagraph.py · CUDAGraphRunner / CUDAGraphTransform / to_arg_descriptor](https://github.com/Lightning-AI/lightning-thunder/blob/697b83fe17b1843f0136f25a266bf9ebe0b09640/thunder/transforms/cudagraph.py)
- 학습에 쓰는 법: 파이썬 오버헤드가 큰 작은 모델 학습 스텝을 그래프로
- 함정: 정적 버퍼 복사 비용이 생김 — 입력이 큰데 커널이 적으면 이득 작음

### [NVIDIA-NeMo/Megatron-Bridge](../../analyses/NVIDIA-NeMo__Megatron-Bridge.md)

- 근거: [docs/performance-guide.md · CUDA graph to eliminate repeated static host code execution](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/2e5d458814049b7b4d9bbd20ec1ce5955d70dda8/docs/performance-guide.md)
- 학습에 쓰는 법: 작은 커널이 많은 모델(작은 hidden, FP8 이득이 안 보일 때)에 우선 적용.
- 함정: 가변 길이·토큰 드롭 없는 MoE는 제한적.
- 함정: PP>1이면 정적 버퍼 10GB 이상 가능.

### [NVIDIA/TensorRT](../../analyses/NVIDIA__TensorRT.md)

- 근거: [samples/trtexecCommon/sampleInference.cpp · EnqueueGraph](https://github.com/NVIDIA/TensorRT/blob/249202464db09fcc17661af1c51a7f9c282e94cd/samples/trtexecCommon/sampleInference.cpp)
- 학습에 쓰는 법: 고정 모양 추론은 그래프 캡처
- 함정: 그래프 재생 중엔 층별 타이밍 수집이 안 됨(경고 출력)

### [NVIDIA/cuda-samples](../../analyses/NVIDIA__cuda-samples.md)

- 근거: [cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs_capture.cu · cudaGraphsUsingStreamCapture](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs_capture.cu)
- 학습에 쓰는 법: 고정 형상 학습 단계 전체를 그래프로

### [NVIDIA/cudnn-frontend](../../analyses/NVIDIA__cudnn-frontend.md)

- 근거: [docs/developer/misc.mdx · Native CUDA Graph API (populate_cuda_graph / update_cuda_graph)](https://github.com/NVIDIA/cudnn-frontend/blob/d7bf98fe0f02aa17ff2fb7cb248a623f8c6c3ca3/docs/developer/misc.mdx)
- 효과: claim: user object 가 붙은 그래프는 작은 그래프에서 재생당 약 1-2 us 추가; source: docs/developer/misc.mdx; conditions: H100, CUDA 13
- 학습에 쓰는 법: 주소만 바뀌는 반복 스텝을 재캡처 없이 그래프로.
- 함정: CUDNN_CUDA_GRAPH_RETENTION=none 이면 계획 수명을 앱이 관리해야 — 아니면 낡은 코드 재생

### [NVIDIA/nccl-tests](../../analyses/NVIDIA__nccl-tests.md)

- 근거: [src/common.cu · cudaGraphLaunches (cudaGraphInstantiate / cudaGraphLaunch)](https://github.com/NVIDIA/nccl-tests/blob/826b3e67e00e479cba37196806a5e310bf1adb20/src/common.cu)
- 학습에 쓰는 법: 통신 커널도 그래프 캡처 가능함을 확인하고 학습 스텝 그래프에 넣는다

### [NVIDIA/physicsnemo](../../analyses/NVIDIA__physicsnemo.md)

- 근거: [physicsnemo/utils/capture.py · _StaticCapture._cuda_graph_forward](https://github.com/NVIDIA/physicsnemo/blob/9e5d1e171a883940ba3cd512cabbf3abf559bac1/physicsnemo/utils/capture.py)
- 학습에 쓰는 법: 작은 대리모델·정책망 학습 스텝의 launch 오버헤드 제거
- 함정: 분산 학습에선 녹화 전 barrier + 임시 sleep(PHYSICSNEMO_CUDA_GRAPH_CAPTURE_DELAY, 기본 10초) — PyTorch 이슈 우회
- 함정: 기울기는 zero_grad(set_to_none=True) 로, 다른 그래프가 같은 기울기를 쓰면 잘못된 메모리 접근
- 함정: 모델 meta.cuda_graphs 가 False 면 자동으로 끔

```
if self.iteration < self.cuda_graph_warmup:   # 기본 11 (DDP)
    self.replay_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(self.replay_stream): output = self._amp_forward(...)
...
with torch.cuda.graph(self.graph): output = self._amp_forward(...)
self.graph.replay()
```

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

### [apache/tvm](../../analyses/apache__tvm.md)

- 근거: [src/relax/transform/rewrite_cuda_graph.cc · CUDAGraphRewritePlanner](https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/src/relax/transform/rewrite_cuda_graph.cc)
- 학습에 쓰는 법: 정책 추론·환경 스텝에서 모양이 고정된 구간만 그래프로 캡처

```
* A region is a subgraph of the Relax function that are executed statically. A region is executed
* statically if 1) it only depends on the memory allocated internally in the Relax function with
* constant shapes, 2) it only contains kernel launches (there are no control flow).
```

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

### [flashinfer-ai/flashinfer](../../analyses/flashinfer-ai__flashinfer.md)

- 근거: [include/flashinfer/attention/scheduler.cuh · enable_cuda_graph / padded_batch_size](https://github.com/flashinfer-ai/flashinfer/blob/a27e4bdf46a97cbcb71cadc738245ab9041f8166/include/flashinfer/attention/scheduler.cuh)
- 학습에 쓰는 법: 가변 크기 스텝을 그래프로 묶으려면 버퍼·그리드는 최대치로 고정하고 실제 크기는 장치 메모리의 인덱스로 전달
- 함정: 그래프 모드에선 split_kv 를 항상 켬(조건이 길이에 따라 바뀌면 그래프 무효) — 짧은 배치에서 약간 손해

```
// When CUDA graphs are enabled, the lengths of sequences determined by qo_indptr_h can vary.
// We assume that the dummy data based on which the CUDA graph is created fixes the maximum number of tokens.
const uint64_t max_seq_len = total_num_rows - batch_size + 1;
```

### [google-deepmind/mujoco_playground](../../analyses/google-deepmind__mujoco_playground.md)

- 근거: [third_party/reaf_sim/reaf/simulation/torch/_src/core/simulator.py · Simulator._maybe_capture_graphs / register_graph_capture_callback](https://github.com/google-deepmind/mujoco_playground/blob/6f0fd184bcc6e14d2cc30cb14a64b3fb0a16c918/third_party/reaf_sim/reaf/simulation/torch/_src/core/simulator.py)
- 학습에 쓰는 법: 물리 스텝·리셋·상수 재계산을 각각 graph 로 두고, 도메인 랜덤화로 모델을 바꾸면 graph 를 자동 무효화.
- 함정: set_const 는 레벨별 별도 graph(_set_const_graph_captures)
- 함정: 모델 필드를 TorchWrapper 밖에서 직접 바꾸면 추적·무효화 안 됨

```
with wp.ScopedCapture(device=self._xpu_device) as capture:
  mjw.step(self._model, self._data)
self._graph_captures["step"] = capture.graph
self._model_torch.register_graph_capture_callback(self._graph_captures.clear)
```

### [google-deepmind/mujoco_warp](../../analyses/google-deepmind__mujoco_warp.md)

- 근거: [mujoco_warp/_src/cli.py · unroll](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/cli.py)
- 학습에 쓰는 법: RL 스텝을 그래프 재생 1번으로
- 함정: 캡처 전 할당·eager 워밍업 1프레임 필수, dt·launch 차원이 바뀌면 재캡처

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

### [mlcommons/training_results_v6.0](../../analyses/mlcommons__training_results_v6.0.md)

- 근거: [NVIDIA/benchmarks/llama2_70b_lora/implementations/nemo/callback_warmup.py · FullCudaGraphWrapper (MCORE_CUDA_GRAPH, cuda_graph_warmup_steps)](https://github.com/mlcommons/training_results_v6.0/blob/eabf23a07b2a0c60a289ff871dc3a46fff0d0421/NVIDIA/benchmarks/llama2_70b_lora/implementations/nemo/callback_warmup.py)
- 학습에 쓰는 법: 고정 형상 학습 스텝은 이터 전체를 그래프로
- 함정: CUDA_DEVICE_MAX_CONNECTIONS=1, TORCH_NCCL_AVOID_RECORD_STREAMS=1 같이 설정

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

### [ref/nvidia](../../analyses/ref__nvidia.md)

- 근거: [https://arxiv.org/html/2603.07685v2 · 4.3.6 CUDA Graphs](https://github.com/ref/nvidia/blob/0000000000000000000000000000000000000000/https://arxiv.org/html/2603.07685v2)
- 효과: claim: GB200 DeepSeek-V3 종단 ~10%, 메모리 ~7 GB 추가; source: https://arxiv.org/html/2603.07685v2; conditions: ''
- 학습에 쓰는 법: CPU 런치 병목 제거.
- 함정: 드롭리스 MoE 동적 모양은 호스트 동기 필요 — 동기 없는 커널과 함께

### [shacklettbp/madrona](../../analyses/shacklettbp__madrona.md)

- 근거: [src/mw/cuda_exec.cpp · makeTaskGraphRunGraph (cuGraphAddKernelNode, cuGraphInstantiate)](https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/cuda_exec.cpp)
- 학습에 쓰는 법: Python에서 step() 한 번이 그래프 한 번 재생

### [su2code/SU2](../../analyses/su2code__SU2.md)

- 근거: [Common/src/linear_algebra/CSysMatrixGPU.cu · InstantiateOrUpdateGraph / cudaStreamBeginCapture(aux_stream)](https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/Common/src/linear_algebra/CSysMatrixGPU.cu)
- 학습에 쓰는 법: 버퍼 포인터가 바뀌는 학습 스텝도 그래프를 버리지 말고 cudaGraphExecUpdate로 인자만 갈아 끼운다
- 함정: 매 호출 재인스턴스화는 그냥 launch보다 비싸다 — 토폴로지가 같으면 Update만

```
cudaGraphInstantiate ... allocates and builds the executable graph, at a cost that grows with the node count
..., so doing it on every call would cost more than simply launching the kernels ...
cudaGraphExecUpdate keeps the executable graph and only rewrites the kernel arguments that changed
if (cudaGraphExecUpdate(exec, graph, &info) == cudaSuccess) return;
```

### [tinygrad/tinygrad](../../analyses/tinygrad__tinygrad.md)

- 근거: [tinygrad/engine/jit.py · _TinyJit.__call__ / CapturedJit](https://github.com/tinygrad/tinygrad/blob/2fd7d3f80f6e58c9a7c04510e8c499c2cb12305d/tinygrad/engine/jit.py)
- 학습에 쓰는 법: 학습 스텝 함수를 TinyJit 처럼 '두 번째 호출 캡처'로 만들면 초기화 부작용 없이 그래프화
- 함정: 두 번째 호출에서 캡처 — 첫 호출의 지연 초기화가 캡처에 섞이지 않게
- 함정: 텐서가 아닌 반환값은 캡처 불가(_check_no_non_tensor_return)

```
self.cnt: int = 2 if self.fxn is None else 0
if not JIT or self.cnt == 0:
elif self.cnt == 1:
  if DEBUG >= 1: print(f"JIT captured {len(self._exports)} exports with {len(input_buf_uops)} inputs")
```

