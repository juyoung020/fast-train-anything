# Fuse consecutive vector ops inside the integrator (abs, scale, addconst, inv etc.) into one kernel (cv_usefused) (`fused-integrator-vector-ops`)

- Category: `kernel-fusion`
- Bottleneck: `launch-overhead`, `memory-roundtrip`
- Repositories: 1

Also known as: Fuse consecutive vector ops inside the integrator (abs, scale, addconst, inv, etc.) into one kernel (cv_usefused)

## Cases

### [llnl/sundials](../../analyses/llnl__sundials.md)

- Evidence: [src/cvode/cvode_fused_gpu.cpp · cvEwtSetSS_kernel / cvEwtSetSS_fused, cvCheckConstraints_fused](https://github.com/llnl/sundials/blob/312fc0f3684f27209ca9dc9249d194436eb41a7a/src/cvode/cvode_fused_gpu.cpp), [src/cvode/cvode.c · cv_mem->cv_usefused](https://github.com/llnl/sundials/blob/312fc0f3684f27209ca9dc9249d194436eb41a7a/src/cvode/cvode.c)
- Use in training: Bundle chains of elementwise ops in a GPU integration step into one kernel to cut launches and global memory round trips.
- Pitfalls: Fused path only in GPU builds (CUDA/HIP); default cv_usefused=FALSE

```
// N_VAbs(ycur, tempv); N_VScale(reltol, tempv, tempv);
// N_VAddConst(tempv, Sabstol, tempv); N_VInv(tempv, weight);
sunrealtype tmp = abs(ycur[i]);
tempv[i]        = reltol * tmp + Sabstol;
weight[i]       = one / tempv[i];
```

