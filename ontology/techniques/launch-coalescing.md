# 탐욕 맵 융합(greedy_fuse)으로 이웃 맵·병렬 맵을 하나로 합쳐 중간 배열 왕복 제거 (`launch-coalescing`)

- 분류: `launch-sync`
- 병목: `host-sync`, `launch-overhead`, `memory-bandwidth`, `python-overhead`, `tail-latency`
- 사용 저장소: 6개

다른 이름: multi_tensor_apply — 텐서 주소·크기·블록→(텐서,청크) 표를 커널 인자 구조체로 넘겨 텐서 수백 개를 launch 몇 번으로 / 같은 광학계·파장의 피연산자 광선을 하나의 슈퍼 번들로 묶어 trace 1회, 각 피연산자는 슬라이스만 읽음 / 같은 형태 청크 여러 개(최대 MAX_FUSED_TRANSFER_CHUNKS)를 4KB 커널 인자 버퍼에 by-value 구조체로 넣어 런치 하나로 — 청크별 런치 폭주와 장치 측 인자 업로드 제거 / 독립 빌드 K 개를 한 launch 로 / 서로 독립인 작은 커널 여러 개(옵티마이저 갱신 등)를 하나로 묶어 발사 오버헤드 제거(인자 수 상한) / 탐욕 맵 융합(greedy_fuse)으로 이웃 맵·병렬 맵을 하나로 합쳐 중간 배열 왕복 제거

## 사례

### [ECLIPSE-AI4Science/gradsolve](../../analyses/ECLIPSE-AI4Science__gradsolve.md)

- 근거: [gradsolve/cuda/parlaunch.py · build_parallel](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/parlaunch.py), [gradsolve/cuda/onelaunch.py · build_onelaunch](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/onelaunch.py)
- 학습에 쓰는 법: 서로 다른 환경 종류를 하나의 커널 launch 로 묶어 가장 느린 개체 대기를 한 번만 치른다.

```
two launches cost the sum of their slowest trajectories; one launch costs about the larger
```

### [LMCache/LMCache](../../analyses/LMCache__LMCache.md)

- 근거: [csrc/cuda/mem_kernels.cu · FusedTransferPack, load_and_reshape_multi_layer_fused_kernel](https://github.com/LMCache/LMCache/blob/c8aea156c6f03d316825305415a9ca3926c3e740/csrc/cuda/mem_kernels.cu)
- 학습에 쓰는 법: 작은 배열 여러 개를 옮기는 커널은 포인터·길이 묶음을 커널 인자로 넘겨 한 번에 런치(인자 4KB 한도 안에서)
- 함정: 청크 길이가 달라 grid.x 보다 짧은 청크는 n_tok 으로 조기 종료

```
// One chunk of a fused transfer. The whole pack travels by value in the
// kernel-arg buffer (a full pack fits the 4 KB limit), so a fused launch
// needs no device-side parameter upload.
const int chunk_id = blockIdx.z / k_or_v_size;
```

### [NVIDIA/apex](../../analyses/NVIDIA__apex.md)

- 근거: [csrc/multi_tensor_apply.cuh · TensorListMetadata / multi_tensor_apply](https://github.com/NVIDIA/apex/blob/dd26d1c2da71fe2b93242976c2e1c69b7e4dc991/csrc/multi_tensor_apply.cuh)
- 학습에 쓰는 법: 정책·가치망 파라미터 수십~수백 개를 매 스텝 옵티마이저가 텐서별 커널로 돌리지 않게 묶는다
- 함정: 표 용량은 커널 인자 크기 한도에 묶임 — depth(텐서 리스트 수)가 클수록 한 번에 담는 텐서 수 감소
- 함정: 텐서가 걸쳐 끝나면 마지막 텐서를 다음 배치 0번으로 옮겨 이어 처리(코드)

```
constexpr int depth_to_max_tensors[6] = {110, 64, 48, 36, 30, 24};   // 커널 인자 4KB 한도에 맞춘 용량
constexpr int depth_to_max_blocks[6] = {320, 320, 320, 320, 320, 320};
tl.block_to_tensor[loc_block_info] = loc_tensor_info - 1;
tl.block_to_chunk[loc_block_info] = chunk;
if (tensors_full || blocks_full || last_chunk) multi_tensor_apply_kernel<<<loc_block_info, block_size, 0, stream>>>(...);
```

### [openxla/xla](../../analyses/openxla__xla.md)

- 근거: [xla/backends/gpu/hlo/transforms/fusion/horizontal_fusion.cc · Maximum total kernel arguments (deduplicated inputs + outputs)](https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/backends/gpu/hlo/transforms/fusion/horizontal_fusion.cc)
- 학습에 쓰는 법: 파라미터 텐서마다 따로 도는 Adam 갱신을 multi-tensor 하나로 묶는 것과 같은 원리
- 함정: 커널 인자 총량 제한(CUDA 파라미터 크기) 때문에 묶음 크기 상한

### [optiland/optiland](../../analyses/optiland__optiland.md)

- 근거: [optiland/optimization/batched_evaluator.py · BatchedRayEvaluator](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/optiland/optimization/batched_evaluator.py)
- 학습에 쓰는 법: 보상 항목마다 따로 시뮬·레이캐스트하지 말고 한 번의 배치 호출 결과를 나눠 씀

```
# group every operand that requires real rays with the same optic and wavelength into one
# super-bundle ... traced together in one optic.trace_generic call
```

### [spcl/dace](../../analyses/spcl__dace.md)

- 근거: [dace/transformation/auto/auto_optimize.py · greedy_fuse](https://github.com/spcl/dace/blob/d9a2480f10059924f9ae6f48a6ec6b6ff412e131/dace/transformation/auto/auto_optimize.py), [dace/transformation/dataflow/map_fusion.py · MapFusion](https://github.com/spcl/dace/blob/d9a2480f10059924f9ae6f48a6ec6b6ff412e131/dace/transformation/dataflow/map_fusion.py)
- 학습에 쓰는 법: 원소별 연산 연쇄를 한 커널로

