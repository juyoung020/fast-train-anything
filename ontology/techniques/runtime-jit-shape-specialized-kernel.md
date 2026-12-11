# 헤드 차원·dtype 별 JIT 컴파일 + 아키텍처별 사전 빌드 cubin/jit-cache 휠 (`runtime-jit-shape-specialized-kernel`)

- 분류: `jit-compilation`
- 병목: `developer-time`, `instruction-throughput`, `recompilation`, `register-pressure`
- 사용 저장소: 3개

다른 이름: @tilelang.jit 이 첫 호출 형상·상수 인자로 커널 특수화 / 설치 시 컴파일 없이 형상·블록 상수를 박아 런타임 JIT(NVCC/NVRTC) 컴파일 후 캐시 / 헤드 차원·dtype 별 JIT 컴파일 + 아키텍처별 사전 빌드 cubin/jit-cache 휠

## 사례

### [deepseek-ai/DeepGEMM](../../analyses/deepseek-ai__DeepGEMM.md)

- 근거: [csrc/runtime/jit.hpp · JIT 런타임(nvcc_flags)](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/runtime/jit.hpp), [csrc/jit_kernels/impls/sm90_fp8_gemm_1d2d.hpp · 커널 템플릿 인스턴스 생성](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/impls/sm90_fp8_gemm_1d2d.hpp)
- 학습에 쓰는 법: N·K 고정, M 만 변하는 GEMM 은 N·K·블록을 상수로 박은 JIT 커널로 루프 완전 언롤
- 함정: 첫 호출 컴파일 지연 — 학습 시작 전 예열 필요
- 함정: NVCC 12.9 부터 FFMA 인터리빙을 컴파일러가 해 주어 이전의 SASS 후처리 최적화 제거(README 2025.07.20)

### [flashinfer-ai/flashinfer](../../analyses/flashinfer-ai__flashinfer.md)

- 근거: [README.md · flashinfer-jit-cache / flashinfer download-kernels](https://github.com/flashinfer-ai/flashinfer/blob/a27e4bdf46a97cbcb71cadc738245ab9041f8166/README.md)
- 학습에 쓰는 법: 학습 클러스터에 형상별 커널을 미리 빌드해 배포, 첫 스텝 컴파일 지연 제거
- 함정: 커널 휠 버전이 본체와 정확히 맞아야 함, 아니면 무시되고 JIT 로 폴백(README)

### [tile-ai/tilelang](../../analyses/tile-ai__tilelang.md)

- 근거: [README.md · @tilelang.jit](https://github.com/tile-ai/tilelang/blob/b24128c1e862baee0cfc6556d46c814cd16cd9f6/README.md)
- 학습에 쓰는 법: 고정 형상 학습 루프에 맞춤
- 함정: 형상이 자주 바뀌면 재컴파일 비용

