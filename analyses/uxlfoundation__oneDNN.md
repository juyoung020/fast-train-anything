# uxlfoundation/oneDNN

## 개요
PyTorch/TF/OpenVINO/ORT 의 CPU 딥러닝 백엔드. Xbyak JIT, 핵심 커널은 BRGeMM.

## 기법
1. **런타임 JIT** (`runtime-jit-asm-kernel`): `src/cpu/x64/jit_generator.hpp`.
2. **누산기 레지스터 배정** (`register-blocked-microkernel`): `jit_brgemm_kernel.cpp`
```cpp
Vmm accm(int ld_block, int bd, int ld) const noexcept {
    return Vmm(max_effective_vregs - 1 - (bd * ld_block + ld));
}
```
누산기를 레지스터 파일 위에서부터, 브로드캐스트/로드는 그 아래. post-op 이 쓰는 레지스터만큼 타일이 줄어든다.
3. **Batch-reduce GEMM** (`batch-reduce-gemm`): C += Σ A_i B_i 를 한 커널에서.
4. **post-ops 융합** (`epilogue-fusion`).
5. **AMX/VNNI/bf16** (`matrix-extension-outer-product`).
6. **블록 형식 nChw16c** (`simd-element-packing`).
7. **프리미티브 캐시** (`jit-kernel-compile-cache`).
8. **prefetchw** (`software-prefetch-distance`).

## 검증·측정
benchdnn(정확도·성능 모드), `ONEDNN_VERBOSE`, JIT 덤프(`inspecting_jit.md`), `ONEDNN_MAX_CPU_ISA` 로 ISA 낮춰 비교.

## 학습에 쓰는 법
가변 형태는 버킷팅해 JIT 캐시 적중 유지, CPU 추론 Linear+bias+act 융합, 연속 연산 사이 블록 형식 유지.

## 출처
- https://github.com/uxlfoundation/oneDNN/blob/524046ff905374b6403985c0b0d868b08f07587d/src/cpu/x64/brgemm/jit_brgemm_kernel.cpp
- https://github.com/uxlfoundation/oneDNN/blob/524046ff905374b6403985c0b0d868b08f07587d/doc/ukernel_api/operations/brgemm.md
- https://github.com/uxlfoundation/oneDNN/blob/524046ff905374b6403985c0b0d868b08f07587d/doc/common_concepts/understanding_memory_formats.md
