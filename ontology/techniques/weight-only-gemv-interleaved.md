# W4A16 GEMV — 출력 4행을 인터리브 저장해 스레드가 float4(int4 32개)로 읽고 레지스터에서 역양자화 (`weight-only-gemv-interleaved`)

- 분류: `kernel-structure`
- 병목: `latency-bound`, `memory-bandwidth`
- 사용 저장소: 1개

다른 이름: W4A16 GEMV — 출력 4행을 인터리브 저장해 스레드가 float4(int4 32개)로 읽고 레지스터에서 역양자화, shfl_xor 16·8·1 로 인터리브된 부분합만 축약

## 사례

### [mit-han-lab/llm-awq](../../analyses/mit-han-lab__llm-awq.md)

- 근거: [awq/kernels/csrc/quantization_new/gemv/gemv_cuda.cu · gemv_kernel, warp_reduce](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/kernels/csrc/quantization_new/gemv/gemv_cuda.cu)
- 학습에 쓰는 법: 배치 1~4 의 저비트 정책 추론은 GEMM 대신 128비트 적재 GEMV + 부분 워프 셔플 축약
- 함정: 인터리브 저장 형식이 커널에 묶여 가중치 재배치가 필요(offline-weight-repack)
- 함정: TRT-LLM weightOnlyBatchedGemv 에서 가져온 구조(파일 머리 주석)

```
// use float4 to load weights, each thread load 32 int4 numbers (1 x float4, 128 bit)
*((float4*)(local_qweights)) = *((float4*)(blk_weight_ptr + (idx * kInterleave * IC + kk)/ PACK_FACTOR));
// T0 + T1 + T8 + T9 + T16 + T17 + T24 + T25 (kInterleave = 4)
fpsum[i] += __shfl_xor_sync(~0, fpsum[i], 16);
fpsum[i] += __shfl_xor_sync(~0, fpsum[i], 8);
fpsum[i] += __shfl_xor_sync(~0, fpsum[i], 1);
```

