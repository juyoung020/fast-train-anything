# 큰 상태는 궤적당 워프 1개(opt-in) (`warp-per-entity`)

- 분류: `kernel-structure`
- 병목: `latency-bound`, `low-occupancy`, `register-pressure`
- 사용 저장소: 2개

다른 이름: GPU 모드에서 라이다 시스템 호출 1번에 워프 1개, 레인마다 광선 하나씩 BVH 추적 / 큰 상태는 궤적당 워프 1개(opt-in)

## 사례

### [ECLIPSE-AI4Science/gradsolve](../../analyses/ECLIPSE-AI4Science__gradsolve.md)

- 근거: [gradsolve/cuda/cuda_rodas5p.py · build(layout='warp')](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/cuda_rodas5p.py), [gradsolve/cuda/kernels/rodas5p_warp_block.cu.in · WarpShared](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/kernels/rodas5p_warp_block.cu.in)
- 학습에 쓰는 법: 상태가 커서 레지스터에 안 들어가면 32 lane 이 개체 하나를 나눠 맡는다.
- 함정: opt-in 스파이크 단계

### [Emerge-Lab/gpudrive](../../analyses/Emerge-Lab__gpudrive.md)

- 근거: [src/sim.cpp · lidarSystem](https://github.com/Emerge-Lab/gpudrive/blob/aa48a431ed127a37610cc2176db30ec73d0c55df/src/sim.cpp)
- 학습에 쓰는 법: 에이전트당 내부 병렬 작업(광선·센서 샘플)은 워프 레인에 나눔
- 함정: 같은 소스가 CPU 모드에선 순차 루프 —

```
#ifdef MADRONA_GPU_MODE
  int32_t idx = threadIdx.x % 32;
  while (idx < consts::numLidarSamples) { traceRay(idx, ...); idx += 32; }
#else
  for (CountT i = 0; i < consts::numLidarSamples; i++) traceRay(i, ...);
```

