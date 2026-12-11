# alibaba/MNN 분석

## 개요
경량 추론 엔진. CPU(ARMv7/v8/v8.2 fp16·sdot/v8.6 i8mm/SME2, x86 AVX2/512), GPU(OpenCL·Metal·Vulkan·CUDA), 그리고 transformers/llm 의 온디바이스 LLM 엔진. 커밋 `052fca7`.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| KV-INT8 은 짧은 문맥 prefill 5–14% 하락 | docs/transformers/llm.md | Metal, 손해 쪽 수치 |

## 기법
1. **12x8 손 어셈블리 GEMM** (`source/backend/cpu/arm/arm64/MNNPackedMatMul.S`). v0~v2=A(12), v3~v4=B(8), v8~v31=C 24개. 첫 반복을 `fmul`로 해 누산기 0 초기화를 없애고 k를 2회 언롤. 나머지 열은 `MNNPackedMatMulRemain.S`.
2. **에필로그 융합 클램프** — postParameters의 min/max를 v6/v7에 dup해 출력 직전 적용.
3. **Strassen 비용 게이트** (`StrassenMatmulComputor.cpp::_generateMatMul`). 덧셈 7·4·4배 읽기쓰기 비용 × penalty 를 곱셈 절약량과 비교, 이득일 때만 한 단계 재귀.
4. **지연 메모리 배치** (`BufferAllocator.cpp::DeferBufferAllocator`). alloc/free 를 실행 전에 흉내 내며 노드를 왼쪽으로 합치고(`fuse_to_left`), `compute()` 에서 오프셋만 확정한 뒤 한 번 realloc 하여 텐서 포인터를 base+offset 으로 지정.
5. **KV 캐시 양자화·플래시 어텐션 비트필드** (`docs/transformers/llm.md::attention_mode`).
6. **mmap·chunk** — 가중치/KV mmap, 토큰 분할 처리로 피크 메모리 억제.
7. **이종 코어 분할** — SME2 코어와 NEON 코어 작업량 비율을 prefill/decode 별로 지정.

## 검증·측정
연산자 단위 테스트(test/), llm_bench 의 prefill/decode 분리 측정.

## 반면교사
- Strassen penalty 가 코어 상수 + FIXME — 실측 보정 없음.
- dynamic_option 8+n 은 짧은 프롬프트에서 prefill 이 크게 느려진다(문서 인정).

## 출처
- https://github.com/alibaba/MNN/blob/052fca7c26dc63138d83aabf77a94a99e4f4f4ae/source/backend/cpu/arm/arm64/MNNPackedMatMul.S
- https://github.com/alibaba/MNN/blob/052fca7c26dc63138d83aabf77a94a99e4f4f4ae/source/backend/cpu/compute/StrassenMatmulComputor.cpp
- https://github.com/alibaba/MNN/blob/052fca7c26dc63138d83aabf77a94a99e4f4f4ae/source/core/BufferAllocator.cpp
- https://github.com/alibaba/MNN/blob/052fca7c26dc63138d83aabf77a94a99e4f4f4ae/docs/transformers/llm.md
