# 융합 커널을 --fmad=false 와 _rn 내장 함수로 빌드해 파이썬 참조 경로와 비트 단위 일치 (`fma-control`)

- 분류: `precision`
- 병목: `correctness-risk`, `instruction-throughput`, `numerical-drift`
- 사용 저장소: 5개

다른 이름: --fmad=false 로 GPU 결과를 호스트 C 와 비트 수준 일치 / --fmad=false 로 곱·합 따로 반올림(참조 torch 와 근접) / @muladd 로 FMA 명시적 허용 / fmad 스위치(기준은 --fmad=false), CHEAP_CTRL f32 근사 pow / 융합 커널을 --fmad=false 와 _rn 내장 함수로 빌드해 파이썬 참조 경로와 비트 단위 일치

## 사례

### [ECLIPSE-AI4Science/gradsolve](../../analyses/ECLIPSE-AI4Science__gradsolve.md)

- 근거: [gradsolve/cuda/cuda_rodas5p.py · build(fmad=True/False)](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/cuda_rodas5p.py), [gradsolve/cuda/kernels/tsit5_template.cu.in · -DCHEAP_CTRL](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/kernels/tsit5_template.cu.in)
- 학습에 쓰는 법: 검증 빌드는 FMA 끄고 참조와 비트 대조, 학습 빌드는 근사 허용.
- 함정: CHEAP_CTRL 은 oracle 비트 일치를 깸

```
// -DCHEAP_CTRL swaps the per-step f64 pow for an f32 approx (opt-in, NOT oracle-bit-parity).
```

### [ModelCloud/GPTQModel](../../analyses/ModelCloud__GPTQModel.md)

- 근거: [gptqmodel_ext/gptq_block/gptq_block.cu · block_update_kernel (주석 "The host compiles with --fmad=false")](https://github.com/ModelCloud/GPTQModel/blob/1165802e35751d3914929233385057207e74079a/gptqmodel_ext/gptq_block/gptq_block.cu)
- 학습에 쓰는 법: 커널 포팅 후 참조와 비트 대조가 필요하면 FMA 축약을 끄고 반올림 모드를 명시

```
// Keep the eager column order, round-to-nearest-even and separate
// multiply/subtract operations. The host compiles with --fmad=false.
```

### [gyuLee21/2026_AI_Pilot_Challenge-1st_Solution](../../analyses/gyuLee21__2026_AI_Pilot_Challenge-1st_Solution.md)

- 근거: [cuda_fdm/tests/cuda_rt.py · --fmad=false](https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/cuda_fdm/tests/cuda_rt.py)
- 학습에 쓰는 법: 포팅 검증 단계에선 FMA 를 꺼 호스트와 0 오차 대조, 이후 켜서 비교.
- 함정: FMA 를 끄면 약간 느려짐

### [juyoung020/jsbsim-f16-cuda](../../analyses/juyoung020__jsbsim-f16-cuda.md)

- 근거: [jsbsim_f16_cuda/fused_core.py · NVRTC_OPTS](https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/jsbsim_f16_cuda/fused_core.py)
- 효과: claim: 커널과 torch 상태 차이 상대 5.3e-14; source: docs/benchmarks.md; conditions: float64
- 학습에 쓰는 법: 검증 빌드는 FMA 를 꺼 참조와 비트 근접하게 맞추고, 포화 분기처럼 반올림 민감한 경로의 불일치를 없앤다.
- 함정: FMA 를 끄면 약간 느려질 수 있다(추정). 학습 빌드에서 켜도 되는지는 별도 판정

```
NVRTC_OPTS = ["-std=c++17", "--fmad=false"]
```

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- 근거: [src/solvers/dgsem/calc_volume_integral.jl · @muladd begin](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dgsem/calc_volume_integral.jl)
- 학습에 쓰는 법: FMA 는 기본 꺼짐인 언어(Julia)에선 핫 파일 단위로 켜고, 비트 대조 검증 시엔 끄기

```
# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance ... we need to opt-in explicitly.
```

