# 필드 마지막 축이 ENVS (env 축이 가장 빠르게 변함), 협력 커널용 배열만 env-first (`soa-layout`)

- 분류: `memory-layout`
- 병목: `memory-bandwidth`, `uncoalesced-access`
- 사용 저장소: 5개

다른 이름: 상태 필드별 배열 + __restrict__ / 아키타입별 테이블, 컴포넌트마다 열(column) 하나 / 전치 SoA [DIM, n] 입출력 / 좌표를 x/y/z 성분별 배열(ld 스트라이드)로 / 필드 마지막 축이 ENVS (env 축이 가장 빠르게 변함), 협력 커널용 배열만 env-first

## 사례

### [ECLIPSE-AI4Science/gradsolve](../../analyses/ECLIPSE-AI4Science__gradsolve.md)

- 근거: [gradsolve/cuda/kernels/tsit5_template.cu.in · tsit5_kernel](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/kernels/tsit5_template.cu.in)
- 학습에 쓰는 법: 배치 상태 버퍼를 [특징, 환경] 순으로 둬 인접 스레드가 연속 주소를 읽게 한다.
- 함정: 호스트 기본 (n, dim) 이라 전치 비용 별도

```
for (int i = 0; i < DIM; ++i) yloc[i] = y0[i * n + tid];   // transposed-SoA load
```

### [Genesis-Embodied-AI/Genesis](../../analyses/Genesis-Embodied-AI__Genesis.md)

- 근거: [genesis/engine/solvers/rigid/data.py · jacobian: shape=(6, ENTITY_DOFS, ENVS)](https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/genesis/engine/solvers/rigid/data.py), [genesis/engine/solvers/rigid/data.py · RigidConfig.enable_constraint_env_first](https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/genesis/engine/solvers/rigid/data.py)
- 학습에 쓰는 법: 스레드 하나가 env 하나면 env 축을 가장 안쪽에, 블록 하나가 env 하나면 env 축을 바깥에
- 함정: 스레드=env 커널과 블록=env 협력 커널은 서로 반대 레이아웃을 원함 — 라벨(COOPERATIVE)로 배열별 선택

### [juyoung020/jsbsim-f16-cuda](../../analyses/juyoung020__jsbsim-f16-cuda.md)

- 근거: [jsbsim_f16_cuda/fused_core.py · CORE_ARGS](https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/jsbsim_f16_cuda/fused_core.py)
- 학습에 쓰는 법: 배치 시뮬 상태를 필드별 텐서로 두고 커널이 같은 텐서를 제자리에서 읽고 써 reset·관측 코드가 그대로 동작하게 한다.

```
REAL* __restrict__ pos, REAL* __restrict__ uvw, REAL* __restrict__ quat,
REAL* __restrict__ pqr, unsigned char* __restrict__ fresh, ...
```

### [samayala22/tinyvlm](../../analyses/samayala22__tinyvlm.md)

- 근거: [vlm/backends/cuda/include/vlm_backend_cuda_kernels.cuh · collocs[0*collocs_ld + i], normals[k*normals_ld + i]](https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/vlm/backends/cuda/include/vlm_backend_cuda_kernels.cuh)
- 학습에 쓰는 법: 개체 상태를 성분별 배열로 두어 연속 스레드가 연속 주소를 읽게.

### [shacklettbp/madrona](../../analyses/shacklettbp__madrona.md)

- 근거: [src/mw/device/state.cpp · StateManager::resizeArchetype](https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/device/state.cpp)
- 학습에 쓰는 법: 관측 텐서로 내보낼 열을 그대로 PyTorch 텐서로 노출(복사 없음)

