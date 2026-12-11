# 커널 데코레이터로 launch_bounds·cuda_max_registers(__maxnreg__)·공유메모리 스필 허용 지정 (`register-cap-sweep`)

- 분류: `registers-occupancy`
- 병목: `low-occupancy`, `register-pressure`
- 사용 저장소: 2개

다른 이름: megakernel 블록 32 스레드×16 블록이 SM 에 상주하도록 레지스터 128 상한 / 커널 데코레이터로 launch_bounds·cuda_max_registers(__maxnreg__)·공유메모리 스필 허용 지정

## 사례

### [NVIDIA/warp](../../analyses/NVIDIA__warp.md)

- 근거: [warp/_src/context.py · kernel (launch_bounds, cuda_max_registers, enable_cuda_smem_spilling)](https://github.com/NVIDIA/warp/blob/b23ce6a75ef9bd67f3aa95f1c259fbcc3e3ccfd8/warp/_src/context.py)
- 학습에 쓰는 법: 레지스터 상한을 커널별로 스윕해 occupancy·스필 균형점 찾기
- 함정: smem 스필은 동적 공유메모리 쓰는 커널에선 무시, launch_bounds 같이 쓰라고 권고

```
@wp.kernel(cuda_max_registers=64)          # CUDA 12.4+
@wp.kernel(enable_cuda_smem_spilling=True)  # CUDA 13+, 레지스터 스필을 공유메모리로
```

### [google-deepmind/mujoco_warp](../../analyses/google-deepmind__mujoco_warp.md)

- 근거: [mujoco_warp/_src/solver.py · _megakernel_block_dim](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/solver.py)
- 효과: claim: 상한 없으면 레지스터 255, 상주 블록 절반; source: mujoco_warp/_src/solver.py; conditions: 주석
- 학습에 쓰는 법: 개체당 블록 커널은 레지스터 상한으로 상주 블록 수를 확보한다.

```
# Threads of the megakernel that must fit an SM: 16 blocks of 32 bound it at 128 registers per
# thread. Unbounded it takes 255 and half as many blocks are resident.
```

