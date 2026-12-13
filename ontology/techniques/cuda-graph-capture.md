# Capture and replay the step's kernel sequence (`cuda-graph-capture`)

- Category: `launch-sync`
- Bottleneck: `gpu-idle`, `host-sync`, `launch-overhead`, `python-overhead`
- Repositories: 27

Also known as: Build CUDA graphs directly from the execution plan and reuse them by changing only pointers with update_cuda_graph / Build a bundle of megakernel launches as a CUgraph and replay it every step / CUDA Graph trees - several graphs share one memory pool and replay even across graph breaks / Capture a static-shape training step graph with cuda_graph_impl/cuda_graph_scope (needs fixed-length packing, adds several GB of static buffers) / Capture engine execution (enqueueV3) as a CUDA Graph and replay it (trtexec default on) / Capture mjw.step, forward, reset_data and set_const as separate graphs and replay; invalidate graphs via callback on model change / Capture only the forward+backward of the training step as a CUDA graph, with clipping and optimizer.step outside the graph / Capture the whole optimizer step as a CUDA Graph (lr kept alive as a device tensor) / Capture/replay training step forward, backward, optimizer and FP8 weight updates as CUDA Graphs keyed by shape / Convert the kernel-execution thunk sequence into a command buffer (CUDA Graph) and replay / Find static regions using only constant-shape internal allocations with no control flow and rewrite them into CUDA Graph capture functions / For GPU environments, record and replay the whole horizon of policy forward + env step as one CUDA Graph / Full-iteration CUDA Graph (FullCudaGraphWrapper) / In CUDA Graph mode, fix tile/buffer caps with a dummy max size and only rerun plan (no graph re-capture) / Make the tick a ring of device/host stages, cut only at host stages, one CUDA Graph per segment / On the first decode forward call, warm up on a separate stream then record a CUDA Graph; afterwards copy into static input buffers and replay / Partial CUDA graphs for MoE - capture only the static parts, leaving dispatch to combine outside / Record AQLM kernel-call decode as a CUDA Graph to remove launch cost (3x per README) / Record and replay the group of step kernels as a CUDA Graph, updating only changed parameters / Record collective iterations as a CUDA Graph to measure pure communication time without launch overhead / Record the whole step with wp.ScopedCapture and replay via capture_launch / Record the whole step with wp.ScopedCapture, with capture_while/capture_if conditional nodes / Run a group of kernels at once as a graph via stream capture or explicit node construction / StaticCaptureTraining - after 11 warmup iterations (side stream), record and replay forward+backward+AMP with torch.cuda.graph / Stream-capture a fixed kernel sequence (ILU sweeps x colors) and update only the arguments with cudaGraphExecUpdate on re-call / TinyJit - the first call runs normally, the kernel sequence is captured on the second call, and afterwards the captured linear sequence is replayed with only input buffers swapped (bundled as a device graph) / Transform that caches CUDA Graphs keyed by argument descriptors (shape, dtype, device), copies into static input buffers, then replays

## Cases

### [Cornell-RelaxML/quip-sharp](../../analyses/Cornell-RelaxML__quip-sharp.md)

- Evidence: [lib/utils/graph_wrapper.py · get_graph_wrapper](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/utils/graph_wrapper.py)
- Use in training: When kernels are many and short, like small policy-net rollout inference, replay a graph through one class wrapper
- Pitfalls: Graph must be re-recorded if input shapes change (assumes static arguments)

```
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s): super(GraphWrapper, self).forward(*self.static_args, **self.static_kwargs)
self.graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(self.graph, stream=s): self.static_output = super(...).forward(...)
```

### [KellerJordan/modded-nanogpt](../../analyses/KellerJordan__modded-nanogpt.md)

- Evidence: [track_1_short/perf/cuda_graphs/step_graphs.py · StepGraphs](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/perf/cuda_graphs/step_graphs.py)
- Effect: claim: graphs save about 3.0 s per run; source: track_1_short/perf/cuda_graphs/step_graphs.py; conditions: 'record #360'
- Use in training: Bundle steps that launch thousands of small kernels (RL updates, rollouts) into graphs so the host runs ahead.
- Pitfalls: capture only during warmup; seal() after a self-check comparing against eager loss on the second visit.
- Pitfalls: AccumulateGrad does not run, so p.grad must be wired directly.

### [Lightning-AI/lightning-thunder](../../analyses/Lightning-AI__lightning-thunder.md)

- Evidence: [thunder/transforms/cudagraph.py · CUDAGraphRunner / CUDAGraphTransform / to_arg_descriptor](https://github.com/Lightning-AI/lightning-thunder/blob/697b83fe17b1843f0136f25a266bf9ebe0b09640/thunder/transforms/cudagraph.py)
- Use in training: Capture training steps of small models with high Python overhead as graphs
- Pitfalls: Adds static buffer copy cost; small gain when inputs are large but kernels are few

### [NVIDIA-NeMo/Megatron-Bridge](../../analyses/NVIDIA-NeMo__Megatron-Bridge.md)

- Evidence: [docs/performance-guide.md · CUDA graph to eliminate repeated static host code execution](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/2e5d458814049b7b4d9bbd20ec1ce5955d70dda8/docs/performance-guide.md)
- Use in training: Apply first to models with many small kernels (small hidden, or when FP8 shows no gain).
- Pitfalls: Limited for variable-length or MoE without token drop.
- Pitfalls: With PP>1, static buffers can exceed 10GB.

### [NVIDIA/TensorRT](../../analyses/NVIDIA__TensorRT.md)

- Evidence: [samples/trtexecCommon/sampleInference.cpp · EnqueueGraph](https://github.com/NVIDIA/TensorRT/blob/249202464db09fcc17661af1c51a7f9c282e94cd/samples/trtexecCommon/sampleInference.cpp)
- Use in training: Capture a graph for fixed-shape inference
- Pitfalls: Per-layer timing collection is not possible during graph replay (warning printed)

### [NVIDIA/cuda-samples](../../analyses/NVIDIA__cuda-samples.md)

- Evidence: [cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs_capture.cu · cudaGraphsUsingStreamCapture](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs_capture.cu)
- Use in training: Make a whole fixed-shape training step a graph

### [NVIDIA/cudnn-frontend](../../analyses/NVIDIA__cudnn-frontend.md)

- Evidence: [docs/developer/misc.mdx · Native CUDA Graph API (populate_cuda_graph / update_cuda_graph)](https://github.com/NVIDIA/cudnn-frontend/blob/d7bf98fe0f02aa17ff2fb7cb248a623f8c6c3ca3/docs/developer/misc.mdx)
- Effect: claim: A graph with a user object adds about 1-2 us per replay for small graphs; source: docs/developer/misc.mdx; conditions: H100, CUDA 13
- Use in training: Run repeated steps where only addresses change as a graph without re-capture.
- Pitfalls: With CUDNN_CUDA_GRAPH_RETENTION=none the app must manage plan lifetime - otherwise stale code is replayed

### [NVIDIA/nccl-tests](../../analyses/NVIDIA__nccl-tests.md)

- Evidence: [src/common.cu · cudaGraphLaunches (cudaGraphInstantiate / cudaGraphLaunch)](https://github.com/NVIDIA/nccl-tests/blob/826b3e67e00e479cba37196806a5e310bf1adb20/src/common.cu)
- Use in training: Confirm communication kernels can be graph-captured and put them in the training-step graph

### [NVIDIA/physicsnemo](../../analyses/NVIDIA__physicsnemo.md)

- Evidence: [physicsnemo/utils/capture.py · _StaticCapture._cuda_graph_forward](https://github.com/NVIDIA/physicsnemo/blob/9e5d1e171a883940ba3cd512cabbf3abf559bac1/physicsnemo/utils/capture.py)
- Use in training: Remove launch overhead from small surrogate and policy-network training steps
- Pitfalls: In distributed training, barrier before capture + temporary sleep (PHYSICSNEMO_CUDA_GRAPH_CAPTURE_DELAY, default 10 s) - works around a PyTorch issue
- Pitfalls: Gradients use zero_grad(set_to_none=True); if another graph uses the same gradients, memory access is wrong
- Pitfalls: Automatically turned off if the model's meta.cuda_graphs is False

```
if self.iteration < self.cuda_graph_warmup:   # default 11 (DDP)
    self.replay_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(self.replay_stream): output = self._amp_forward(...)
...
with torch.cuda.graph(self.graph): output = self._amp_forward(...)
self.graph.replay()
```

### [NVIDIA/warp](../../analyses/NVIDIA__warp.md)

- Evidence: [warp/_src/context.py · capture_begin / capture_launch](https://github.com/NVIDIA/warp/blob/b23ce6a75ef9bd67f3aa95f1c259fbcc3e3ccfd8/warp/_src/context.py)
- Use in training: Replace Python step() overhead with a single graph replay
- Pitfalls: No memory allocation or host sync during capture

### [PufferAI/PufferLib](../../analyses/PufferAI__PufferLib.md)

- Evidence: [src/pufferl.cu · rollout_start (gpu_rollout_graph[slot], cudaStreamBeginCapture ... for t<H)](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/pufferl.cu), [src/pufferl.cu · pufferl_forward (for CPU environments only a single-step policy forward is graphed)](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/pufferl.cu)
- Use in training: If both the policy and the GPU sim have fixed shapes, the whole H-step rollout is reduced to one graph launch
- Pitfalls: The first recording time is excluded from the throughput calculation (start_time += dt)
- Pitfalls: Pointers differ per async slot, so graphs are kept separately per slot (train_cudagraph[2])

```
for (int t = 0; t < H; t++) {
    pufferl_forward_step(p, 0, t, stream);
    puf_step(p->vec->envs);
}
cudaStreamEndCapture(stream, &graph); cudaGraphInstantiate(&p->gpu_rollout_graph[slot], graph, 0);
```

### [PyFR/PyFR](../../analyses/PyFR__PyFR.md)

- Evidence: [pyfr/backends/cuda/types.py · CUDAGraph.run](https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/backends/cuda/types.py)
- Use in training: Record dozens of training-step kernels once and replay them, changing only dt and seed as node parameters
- Pitfalls: When a scalar argument such as dt changes, only the node parameters are replaced via stale_kparams (no re-recording)
- Pitfalls: MPI requests express dependencies with event-record nodes inside the graph

```
for node, params in self.stale_kparams.items():
    self.exc_graph.set_kernel_node_params(node, params)
self.exc_graph.launch(stream)
```

### [Vahe1994/AQLM](../../analyses/Vahe1994__AQLM.md)

- Evidence: [notebooks/aqlm_cuda_graph.ipynb · notebook](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/notebooks/aqlm_cuda_graph.ipynb)
- Effect: claim: 3x speedup; source: README.md; conditions: notebook example
- Use in training: For small-batch inference with many custom ops, graph replay can matter more than kernel improvements

### [apache/tvm](../../analyses/apache__tvm.md)

- Evidence: [src/relax/transform/rewrite_cuda_graph.cc · CUDAGraphRewritePlanner](https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/src/relax/transform/rewrite_cuda_graph.cc)
- Use in training: Capture only fixed-shape regions of policy inference and env steps as graphs

```
* A region is a subgraph of the Relax function that are executed statically. A region is executed
* statically if 1) it only depends on the memory allocated internally in the Relax function with
* constant shapes, 2) it only contains kernel launches (there are no control flow).
```

### [breuerpeter/nexus](../../analyses/breuerpeter__nexus.md)

- Evidence: [nexus_uav/_src/core/stages.py · build_ring / partition](https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/nexus_uav/_src/core/stages.py), [nexus_uav/_src/core/loop.py · wp.ScopedCapture / wp.capture_launch](https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/nexus_uav/_src/core/loop.py), [docs/design/execution.md · ## Capture](https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/docs/design/execution.md)
- Effect: claim: PID 1 graph ~19x, PX4 lockstep ~3.7x vs prior CPU ~1.0x; source: docs/design/execution.md; conditions: RTX 5080, reference value
- Use in training: In RL steps, keep only host-bound stages like policy inference and bundle physics, sensors and logging into graphs to eliminate launch overhead
- Pitfalls: Captured graphs replay the same buffers, so all buffers must be allocated before capture
- Pitfalls: If sensor noise is frozen inside the graph, PX4 sees a stuck sensor → use an in-graph device step counter for different noise per replay

```
def partition(ring):  # each maximal run of device stages = 1 segment
    for b in ring:
        if b.stage.kind == "host": ... segments.append(Segment("host", (b.stage,)))
        else: run.append(b.stage)
with wp.ScopedCapture() as cap:
    for st in seg.stages: st.run(tick)
graphs.append(cap.graph)
```

### [flashinfer-ai/flashinfer](../../analyses/flashinfer-ai__flashinfer.md)

- Evidence: [include/flashinfer/attention/scheduler.cuh · enable_cuda_graph / padded_batch_size](https://github.com/flashinfer-ai/flashinfer/blob/a27e4bdf46a97cbcb71cadc738245ab9041f8166/include/flashinfer/attention/scheduler.cuh)
- Use in training: To capture variable-size steps in a graph, fix buffers/grid at the max and pass actual sizes as indices in device memory
- Pitfalls: Graph mode always enables split_kv (a length-dependent condition would invalidate the graph) — slight loss on short batches

```
// When CUDA graphs are enabled, the lengths of sequences determined by qo_indptr_h can vary.
// We assume that the dummy data based on which the CUDA graph is created fixes the maximum number of tokens.
const uint64_t max_seq_len = total_num_rows - batch_size + 1;
```

### [google-deepmind/mujoco_playground](../../analyses/google-deepmind__mujoco_playground.md)

- Evidence: [third_party/reaf_sim/reaf/simulation/torch/_src/core/simulator.py · Simulator._maybe_capture_graphs / register_graph_capture_callback](https://github.com/google-deepmind/mujoco_playground/blob/6f0fd184bcc6e14d2cc30cb14a64b3fb0a16c918/third_party/reaf_sim/reaf/simulation/torch/_src/core/simulator.py)
- Use in training: Keep physics step, reset and constant recompute as separate graphs; auto-invalidate graphs when domain randomization changes the model.
- Pitfalls: set_const uses a separate graph per level (_set_const_graph_captures)
- Pitfalls: changing model fields directly outside TorchWrapper is not tracked or invalidated

```
with wp.ScopedCapture(device=self._xpu_device) as capture:
  mjw.step(self._model, self._data)
self._graph_captures["step"] = capture.graph
self._model_torch.register_graph_capture_callback(self._graph_captures.clear)
```

### [google-deepmind/mujoco_warp](../../analyses/google-deepmind__mujoco_warp.md)

- Evidence: [mujoco_warp/_src/cli.py · unroll](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/cli.py)
- Use in training: RL step as a single graph replay
- Pitfalls: Allocation and one eager warmup frame required before capture; recapture if dt or launch dims change

### [meco-group/campd](../../analyses/meco-group__campd.md)

- Evidence: [src/campd/training/base.py · _TrainCUDAGraphManager._record_and_run](https://github.com/meco-group/campd/blob/ad0a3228791842e5d0dcb38d8fbfac78ff095e20/src/campd/training/base.py), [src/campd/training/base.py · _TrainCUDAGraphManager._replay_and_step](https://github.com/meco-group/campd/blob/ad0a3228791842e5d0dcb38d8fbfac78ff095e20/src/campd/training/base.py)
- Use in training: When small policy/value-network updates are bound by kernel launches, graph only fwd+bwd and do the AMP scaler, clipping and step outside to keep results identical to immediate execution.
- Pitfalls: During warmup_iters (default 3), finish lazy initialization with immediate execution on a side stream, then capture
- Pitfalls: Clear the warmup gradients just before capture so only capture and replay steps are real steps
- Pitfalls: Cannot be used with TorchJD multi-objective aggregation or Accelerate/DDP. Batch size, point count and state dimension must be fixed (the last incomplete batch is skipped)
- Pitfalls: Forces capturable=True on the optimizer param_group

```
with torch.cuda.graph(self._graph, stream=self._graph_stream):
    self.optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast(...):
        losses_g, _, info_g = self.objective.step(self.model, batch)
        total_g = self._sum_losses(losses_g)
    self.scaler.scale(total_g).backward()  # or total_g.backward()
...
self._graph.replay(); self._maybe_clip_grad(...); self.optimizer.step()
```

### [microsoft/dion](../../analyses/microsoft__dion.md)

- Evidence: [dion/cuda_graph.py · CudaGraphOptimizer](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/cuda_graph.py)
- Effect: claim: Turns the host dispatch of a sharded step (tens of ms at several-B scale) into one graph launch; source: dion/cuda_graph.py; conditions: Fixed shapes, no host synchronization
- Use in training: Removes the optimizer-step host overhead for models with many small matrices. The same principle applies to small policy-network updates in RL.
- Pitfalls: Scalars other than lr (weight_decay, beta, etc.) get baked in at capture - a scheduled wd must be passed as a tensor (opt-in), and if not it stays fixed with no error
- Pitfalls: zero_grad(set_to_none=False) is mandatory - the .grad buffer addresses must be fixed for replay
- Pitfalls: Parameters whose grad is None during warmup are permanently excluded from the graph - a pre-capture check fails loudly
- Pitfalls: Do not use with torch.compile (several minutes of compile on the first step), and a graph that captured NCCL hangs destroy_process_group unless release() is called before exit

```
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph, capture_error_mode=self.capture_error_mode):
    self.inner.step()
graph.replay()   # replay once immediately so the capture step is also a real update
```

### [mlcommons/training_results_v6.0](../../analyses/mlcommons__training_results_v6.0.md)

- Evidence: [NVIDIA/benchmarks/llama2_70b_lora/implementations/nemo/callback_warmup.py · FullCudaGraphWrapper (MCORE_CUDA_GRAPH, cuda_graph_warmup_steps)](https://github.com/mlcommons/training_results_v6.0/blob/eabf23a07b2a0c60a289ff871dc3a46fff0d0421/NVIDIA/benchmarks/llama2_70b_lora/implementations/nemo/callback_warmup.py)
- Use in training: For fixed-shape training steps, graph the whole iteration
- Pitfalls: Set together with CUDA_DEVICE_MAX_CONNECTIONS=1 and TORCH_NCCL_AVOID_RECORD_STREAMS=1

### [openxla/xla](../../analyses/openxla__xla.md)

- Evidence: [xla/backends/gpu/runtime/command_buffer_conversion_pass.cc · CommandBufferConversionPass](https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/backends/gpu/runtime/command_buffer_conversion_pass.cc), [xla/backends/gpu/runtime/command_buffer_thunk.cc · CommandBufferThunk](https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/backends/gpu/runtime/command_buffer_thunk.cc)
- Use in training: For JAX steps with many small kernels, cut launch cost with the XLA command-buffer flag

### [pytorch/pytorch](../../analyses/pytorch__pytorch.md)

- Evidence: [torch/_inductor/cudagraph_trees.py · module docstring / CUDAGraphTreeManager](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/cudagraph_trees.py)
- Use in training: With mode="reduce-overhead", remove kernel-launch overhead for small policy-network inference and environment steps
- Pitfalls: The CPU-side allocator state is not updated during replay - the pool-state checkpoint must be restored before recording a new graph
- Pitfalls: Holding a graph output tensor until the next iteration gets it overwritten - clone it or use mark_step

```
we support efficient execution of both A, B and A, B', using only max(mem(A, B), mem(A, B')).
... we track if any outputs of graph A are still live by the time graph B is run,
and make sure graph B doesn't clobber there memory when reusing the CUDA graphs pool.
```

### [ref/nvidia](../../analyses/ref__nvidia-nvfp4-fp8-megatron-moe.md)

- Evidence: [https://arxiv.org/html/2603.07685v2 · 4.3.6 CUDA Graphs](https://arxiv.org/html/2603.07685v2)
- Effect: claim: GB200 DeepSeek-V3 end to end ~10%, ~7 GB extra memory; source: https://arxiv.org/html/2603.07685v2; conditions: ''
- Use in training: Remove the CPU launch bottleneck.
- Pitfalls: Dropless-MoE dynamic shapes need host synchronization - together with sync-free kernels

### [shacklettbp/madrona](../../analyses/shacklettbp__madrona.md)

- Evidence: [src/mw/cuda_exec.cpp · makeTaskGraphRunGraph (cuGraphAddKernelNode, cuGraphInstantiate)](https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/cuda_exec.cpp)
- Use in training: One step() call from Python replays the graph once

### [su2code/SU2](../../analyses/su2code__SU2.md)

- Evidence: [Common/src/linear_algebra/CSysMatrixGPU.cu · InstantiateOrUpdateGraph / cudaStreamBeginCapture(aux_stream)](https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/Common/src/linear_algebra/CSysMatrixGPU.cu)
- Use in training: Even for training steps where buffer pointers change, do not discard the graph - just swap arguments with cudaGraphExecUpdate
- Pitfalls: Re-instantiating every call is more expensive than a plain launch - Update only if the topology is the same

```
cudaGraphInstantiate ... allocates and builds the executable graph, at a cost that grows with the node count
..., so doing it on every call would cost more than simply launching the kernels ...
cudaGraphExecUpdate keeps the executable graph and only rewrites the kernel arguments that changed
if (cudaGraphExecUpdate(exec, graph, &info) == cudaSuccess) return;
```

### [tinygrad/tinygrad](../../analyses/tinygrad__tinygrad.md)

- Evidence: [tinygrad/engine/jit.py · _TinyJit.__call__ / CapturedJit](https://github.com/tinygrad/tinygrad/blob/2fd7d3f80f6e58c9a7c04510e8c499c2cb12305d/tinygrad/engine/jit.py)
- Use in training: Making a training-step function 'capture on the second call' like TinyJit turns it into a graph without initialization side effects
- Pitfalls: Capture on the second call - so lazy initialization of the first call does not mix into the capture
- Pitfalls: Non-tensor return values cannot be captured (_check_no_non_tensor_return)

```
self.cnt: int = 2 if self.fxn is None else 0
if not JIT or self.cnt == 0:
elif self.cnt == 1:
  if DEBUG >= 1: print(f"JIT captured {len(self._exports)} exports with {len(input_buf_uops)} inputs")
```

