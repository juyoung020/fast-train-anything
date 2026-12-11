# typedef 하나로 전체 FP32/FP64 빌드 전환 (`single-source-dual-precision`)

- 분류: `precision`
- 병목: `correctness-risk`, `fp64-throughput`
- 사용 저장소: 2개

다른 이름: REAL=float/double 매크로로 같은 소스를 두 정밀도로 컴파일 / typedef 하나로 전체 FP32/FP64 빌드 전환

## 사례

### [juyoung020/jsbsim-f16-cuda](../../analyses/juyoung020__jsbsim-f16-cuda.md)

- 근거: [jsbsim_f16_cuda/fused_core.py · dict(REAL="float", SQRT="sqrtf", ...) / dict(REAL="double", SQRT="sqrt", ...)](https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/jsbsim_f16_cuda/fused_core.py)
- 학습에 쓰는 법: 학습은 fp32 커널, 검증은 같은 소스의 fp64 커널로 참조와 1e-13 까지 대조한다.

### [radarsimx/radarsimpy](../../analyses/radarsimx__radarsimpy.md)

- 근거: [src/radarsimpy/includes/type_def.pxd · float_t](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/src/radarsimpy/includes/type_def.pxd), [CHANGELOG.md · float_t in type_def.pxd now sets the precision of the whole package](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/CHANGELOG.md)
- 학습에 쓰는 법: FP64 기준 빌드와 FP32 고속 빌드를 같은 소스에서 뽑아 정확도 A/B
- 함정: double 빌드는 메쉬 기하 정밀도도 바뀌어 기준과 결과가 다름(CHANGELOG)

