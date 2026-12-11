# 템플릿 DSL 한 소스에서 백엔드별 커널 생성 (`template-dsl-backends`)

- 분류: `codegen`
- 병목: `algorithmic-complexity`, `developer-time`, `register-pressure`
- 사용 저장소: 4개

다른 이름: @parallel / @parallel_indices 매크로가 백엔드별 커널과 launch 설정을 생성 / 원소별·리덕션·스캔(세그먼트 포함) 커널을 Mako 템플릿으로 생성 / 층별 mustache C 템플릿 + 대상별(AVX512VNNI) 템플릿으로 정적 C 생성, 차원은 템플릿에 상수로 박음 / 템플릿 DSL 한 소스에서 백엔드별 커널 생성

## 사례

### [PyFR/PyFR](../../analyses/PyFR__PyFR.md)

- 근거: [pyfr/backends/cuda/generator.py · CUDAKernelGenerator](https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/backends/cuda/generator.py), [pyfr/backends/base/generator/lanes.py · make_lanemodel](https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/backends/base/generator/lanes.py)
- 학습에 쓰는 법: 보상·관측·동역학을 한 DSL로 쓰고 CPU 검증판과 GPU 판을 같은 소스에서 뽑는다
- 함정: 백엔드마다 SoA 폭·정렬(alignb=128, soasz=32)이 달라 저장 배치 가정을 커널 밖으로 새면 안 됨

```
class CUDAKernelGenerator(BaseGPUKernelGenerator):
    block1d = (64, 1, 1)
    block2d = (32, 8, 1)
    _ptr_arg = '{c}{t}* __restrict__ {n}'
```

### [inducer/pyopencl](../../analyses/inducer__pyopencl.md)

- 근거: [pyopencl/elementwise.py · ElementwiseKernel](https://github.com/inducer/pyopencl/blob/2a79474f598139298ddc29d08af71e86e8a62f34/pyopencl/elementwise.py), [pyopencl/scan.py · GenericScanKernel (is_segmented)](https://github.com/inducer/pyopencl/blob/2a79474f598139298ddc29d08af71e86e8a62f34/pyopencl/scan.py), [pyopencl/reduction.py · ReductionKernel](https://github.com/inducer/pyopencl/blob/2a79474f598139298ddc29d08af71e86e8a62f34/pyopencl/reduction.py)
- 학습에 쓰는 법: 리턴 누적·GAE 같은 역방향 세그먼트 스캔을 범용 스캔 생성기로

### [omlins/ParallelStencil.jl](../../analyses/omlins__ParallelStencil.jl.md)

- 근거: [src/parallel.jl · @parallel](https://github.com/omlins/ParallelStencil.jl/blob/d465585bf8ba687a5125447f28c50368a5627a2f/src/parallel.jl), [src/init_parallel_stencil.jl · @init_parallel_stencil(CUDA|AMDGPU|Metal|Threads, Float64, ndims)](https://github.com/omlins/ParallelStencil.jl/blob/d465585bf8ba687a5125447f28c50368a5627a2f/src/init_parallel_stencil.jl)
- 학습에 쓰는 법: 같은 환경 커널 소스로 GPU·CPU 빌드를 모두 만들어 CPU 빌드로 테스트(cpu-build-of-gpu-source 와 같은 효과).

### [onera/acetone](../../analyses/onera__acetone.md)

- 근거: [src/acetone_nnet/generator/neural_network.py · CodeGenerator (pystache.render, generate_makefile)](https://github.com/onera/acetone/blob/bc1c2c6063d7cd82c0c46147f15e9424ee846cb8/src/acetone_nnet/generator/neural_network.py), [src/acetone_nnet/templates/AVX512VNNI/template_target_file.c.tpl · 대상 HW 템플릿](https://github.com/onera/acetone/blob/bc1c2c6063d7cd82c0c46147f15e9424ee846cb8/src/acetone_nnet/templates/AVX512VNNI/template_target_file.c.tpl)
- 학습에 쓰는 법: 학습한 소형 정책 MLP를 배포·고속 추론용으로 차원 상수 박힌 C 코드로 생성하면 동적 할당·분기 없는 예측 가능한 추론이 된다

