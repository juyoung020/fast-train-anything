# pytorch/FBGEMM (CPU 경로)

## 개요
PyTorch 양자화 CPU 백엔드. asmjit 생성 int8 GEMM·임베딩 조회 + 재양자화 출력 파이프라인.

## 기법
1. **int8 dot 명령** (`int8-dot-instructions`) — `src/GenerateKernelU8S8S32ACC32.cc`:
```cpp
a->vpmaddubsw(res1, AReg, BReg);      // u8×s8 → s16 쌍합 (포화 주의)
a->vpmaddwd(res1, oneReg, res1);      // ×1 → s32
a->vpaddd(acc, res1, acc);
a->vpdpbusd(acc, AReg, B);            // VNNI 한 명령
```
2. **asmjit JIT** (`runtime-jit-asm-kernel`) — GEMM, `EmbeddingSpMDM.cc`.
3. **락 경합 줄인 코드 캐시** (`jit-kernel-compile-cache`, thread-sync-reduction) — `src/CodeCache.h`: shared_lock 조회 → 없으면 unique_lock + promise, 다른 스레드는 shared_future 대기.
4. **재양자화 융합** (`fixed-point-requantization`) — `QuantUtilsAvx2.cc`: 변환 전 클립.
5. **prefetch** — 다음 B 블록, 임베딩 다음 인덱스.
6. **PackBMatrix** 사전 패킹 + 열 오프셋.

## 검증
`src/RefImplementations.cc` 참조 구현 대조, `test/`.

## 출처
- https://github.com/pytorch/FBGEMM/blob/9419988a6dec73ef0f6c9a92e288e17f6671a341/src/GenerateKernelU8S8S32ACC32.cc
- https://github.com/pytorch/FBGEMM/blob/9419988a6dec73ef0f6c9a92e288e17f6671a341/src/CodeCache.h
- https://github.com/pytorch/FBGEMM/blob/9419988a6dec73ef0f6c9a92e288e17f6671a341/src/QuantUtilsAvx2.cc
