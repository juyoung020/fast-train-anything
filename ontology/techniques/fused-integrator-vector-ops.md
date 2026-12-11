# 적분기 내부의 연속 벡터 연산(abs·scale·addconst·inv 등)을 커널 하나로 융합(cv_usefused) (`fused-integrator-vector-ops`)

- 분류: `kernel-fusion`
- 병목: `launch-overhead`, `memory-roundtrip`
- 사용 저장소: 1개

## 사례

### [llnl/sundials](../../analyses/llnl__sundials.md)

- 근거: [src/cvode/cvode_fused_gpu.cpp · cvEwtSetSS_kernel / cvEwtSetSS_fused, cvCheckConstraints_fused](https://github.com/llnl/sundials/blob/312fc0f3684f27209ca9dc9249d194436eb41a7a/src/cvode/cvode_fused_gpu.cpp), [src/cvode/cvode.c · cv_mem->cv_usefused](https://github.com/llnl/sundials/blob/312fc0f3684f27209ca9dc9249d194436eb41a7a/src/cvode/cvode.c)
- 학습에 쓰는 법: GPU 적분 스텝 안의 원소별 연산 사슬을 한 커널로 묶어 launch 와 전역 메모리 왕복을 줄인다.
- 함정: 융합 경로는 GPU 빌드(CUDA/HIP)에서만, 기본 cv_usefused=FALSE

```
// N_VAbs(ycur, tempv); N_VScale(reltol, tempv, tempv);
// N_VAddConst(tempv, Sabstol, tempv); N_VInv(tempv, weight);
sunrealtype tmp = abs(ycur[i]);
tempv[i]        = reltol * tmp + Sabstol;
weight[i]       = one / tempv[i];
```

