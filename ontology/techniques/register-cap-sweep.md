# 커널 데코레이터로 launch_bounds·cuda_max_registers(__maxnreg__)·공유메모리 스필 허용 지정 (`register-cap-sweep`)

- 분류: `registers-occupancy`
- 병목: `low-occupancy`, `register-pressure`
- 사용 저장소: 2개

다른 이름: 최대 레지스터 수 255→96 스윕으로 점유율 17→42 %, 처리량 +24 % / 커널 데코레이터로 launch_bounds·cuda_max_registers(__maxnreg__)·공유메모리 스필 허용 지정

## 사례

### [NVIDIA/warp](../../analyses/NVIDIA__warp.md)

- 근거: [warp/_src/context.py · kernel (launch_bounds, cuda_max_registers, enable_cuda_smem_spilling)](https://github.com/NVIDIA/warp/blob/b23ce6a75ef9bd67f3aa95f1c259fbcc3e3ccfd8/warp/_src/context.py)
- 학습에 쓰는 법: 레지스터 상한을 커널별로 스윕해 occupancy·스필 균형점 찾기
- 함정: smem 스필은 동적 공유메모리 쓰는 커널에선 무시, launch_bounds 같이 쓰라고 권고

```
@wp.kernel(cuda_max_registers=64)          # CUDA 12.4+
@wp.kernel(enable_cuda_smem_spilling=True)  # CUDA 13+, 레지스터 스필을 공유메모리로
```

### [gyuLee21/2026_AI_Pilot_Challenge-1st_Solution](../../analyses/gyuLee21__2026_AI_Pilot_Challenge-1st_Solution.md)

- 근거: [cuda_fdm/tests/profile_regcap.py · regcap sweep](https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/cuda_fdm/tests/profile_regcap.py), [cuda_fdm/tests/cuda_rt.py · CU_JIT_MAX_REGISTERS](https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/cuda_fdm/tests/cuda_rt.py)
- 효과: claim: +24% throughput, occupancy 17% -> 42%; source: cuda_fdm/tests/profile_regcap.py; conditions: RTX 3070 Ti, FP64
- 학습에 쓰는 법: 큰 물리 커널은 레지스터 상한을 스윕해 점유율·스필 균형점을 찾는다.
- 함정: 너무 낮추면 스필로 다시 느려짐 — 스윕으로 정점 찾기

