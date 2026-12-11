# 고정 폭(8) 청크 배열(AoSoA) + 패딩으로 컴파일러 자동 벡터화 유도 (`chunked-aosoa-autovec`)

- 분류: `simd-intrinsics`
- 병목: `instruction-throughput`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PsuAeroacoustics/OpenCOPTER](../../analyses/PsuAeroacoustics__OpenCOPTER.md)

- 근거: [source/opencopter/config.d · enum size_t chunk_size = 8](https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/source/opencopter/config.d), [source/opencopter/memory.d · alias Chunk = double[chunk_size] / allocate_dense_chunk](https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/source/opencopter/memory.d), [source/opencopter/wake.d · actual_wake_history / actual_radial_elements (chunk_size 배수로 올림), compute_filament_induced_velocities](https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/source/opencopter/wake.d), [source/opencopter/math/vectorarray.d · VecChunkT (static foreach + 배열 슬라이스 연산)](https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/source/opencopter/math/vectorarray.d)
- 학습에 쓰는 법: CPU 배치 환경 상태를 (개체/8)×필드×8 청크로 두면 SIMD 폭 그대로 루프가 벡터화된다.
- 함정: README 경고 - -native 빌드는 큰 성능 이득이 있을 수 있지만 이식 불가
- 함정: 패딩 원소가 결과에 섞이지 않게 remaining 처리 필요

```
enum size_t chunk_size = 8;
alias Chunk = double[chunk_size];
immutable actual_radial_elements = radial_elements%chunk_size == 0 ? radial_elements
    : radial_elements + (chunk_size - radial_elements%chunk_size);
```

