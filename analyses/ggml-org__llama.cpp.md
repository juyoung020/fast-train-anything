# ggml-org/llama.cpp — 양자화 중심 C/C++ 추론

## 개요
CPU·CUDA·Metal·Vulkan 등 여러 백엔드를 가진 추론 엔진. 핵심 아이디어는 "가중치는 블록 양자화로 저장, 활성은 즉석 int8(q8_1)로 양자화해 정수 내적". GPU 커널은 dp4a(구형) → int8 MMA(`mma.cuh` tile<16,8,int>)로, CPU 는 NEON vdotq_s32 / vmmlaq_s32(i8mm) / SVE 로 같은 일을 한다.

## 속도 주장
고정 수치 주장 없음(llama-bench 로 사용자 측정).

## 기법
1. **q8_1 활성 양자화 + 정수 내적** — `quantize.cu` quantize_q8_1: 32개 블록마다 d=amax/127, warp_reduce_sum 으로 정수 합 → `ds = (d, d*sum)`. `vecdotq.cuh`:
```cpp
const int vi0 = (v[i] >> 0) & 0x0F0F0F0F;   // 니블 4개 = int8 4개
sumi = ggml_cuda_dp4a(vi0, u[2*i+0], sumi);
return d4 * (sumi * ds8f.x - (8*vdr/QI4_0) * ds8f.y);  // 영점 -8 을 합으로 한 번에
```
2. **세대별 실측 표** — `mmq-config-ampere.cuh` 등 10개 파일에 CASE(형식, 스레드, occupancy, I, J, SRAM 배치, K, stream_k, fallback). MMQ_ITER_K=256(FP4 512).
3. **stream-k + fixup** — `mmq.cuh` mul_mat_q_process_tile 에서 부분합을 tmp_fixup 에 쓰고 정리 커널이 합침.
4. **MMVQ (배치 1~8 디코드)** — `mmvq.cu` calc_nwarps/calc_rows_per_block 이 열 수·아키텍처별 워프 수·블록당 행 수를 정함(RDNA4 는 nwarps=8 이 유리하다는 주석 등).
5. **양자화 KV flash-attention** — `fattn-vec.cuh`: Q 를 Q_i32/Q_ds 로 양자화해 양자화 K 와 정수 내적, KQ_max/KQ_sum 레지스터 온라인 softmax, V_DOT2_F32_F16 가능 시 half2 누적.
6. **CPU 인터리브 재배치** — `repack.cpp` make_block_q4_0x4/x8: 4~8개 블록의 스케일을 앞에 모으고 니블을 인터리브 → vmmlaq 가 여러 행을 동시에.
7. **mmap 가중치** — `src/llama-mmap.cpp`.
8. **투기 디코딩** — `common/speculative.cpp`: 초안 모델(simple·EAGLE3·MTP 등) + n-gram(simple·map-k·cache) 방식. 초안 샘플러를 목표 온도·시드로 재구성(거절 표본식이 맞도록).

## 학습에 쓰는 법
- 엣지(ARM) RL 롤아웃: 정책을 Q4/Q8 로 양자화 + 활성 int8 정수 내적.
- 평가 루프의 긴 문맥은 양자화 KV.

## 검증
- tests/test-backend-ops.cpp: 모든 백엔드 연산을 CPU 와 대조.

## 출처
- https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/ggml/src/ggml-cuda/quantize.cu
- https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/ggml/src/ggml-cuda/vecdotq.cuh
- https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/ggml/src/ggml-cuda/mmq.cuh
- https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/ggml/src/ggml-cuda/mmq-config-ampere.cuh
- https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/ggml/src/ggml-cuda/mmvq.cu
- https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/ggml/src/ggml-cuda/fattn-vec.cuh
- https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/ggml/src/ggml-cpu/arch/arm/quants.c
- https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/ggml/src/ggml-cpu/repack.cpp
- https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/common/speculative.cpp
