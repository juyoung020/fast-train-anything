# KV4 — SmoothAttention(키의 채널 이상치를 쿼리 쪽으로 옮기는 스케일)으로 4비트 KV 오차 완화, 어텐션 커널에서 역양자화해 메모리 대역 한계형으로 (`kv-cache-lowbit-quant`)

- 분류: `kv-cache`
- 병목: `kv-cache-memory`, `memory-bandwidth`
- 사용 저장소: 5개

다른 이름: KV 를 32개 그룹마다 아다마르 회전(H4 레지스터 안 + H8 워프 셔플) 후 2~8비트 양자화, 비트 평면으로 패킹 / KV 를 쓸 때 헤드·토큰 단위로 워프 min/max 통계를 내 int8/int4 비대칭 양자화(영점 정수 반올림 선택), 읽을 때 PRMT 로 역양자화 / KV 캐시를 (아다마르 회전 후) 비대칭 INT4 로 양자화해 페이지 캐시에 저장, 디코드 커널 안에서 역양자화 / KV 캐시를 int8/저비트(TQ3/TQ4)로 저장해 메모리·대역폭 절감, 모드 비트필드로 선택 / KV4 — SmoothAttention(키의 채널 이상치를 쿼리 쪽으로 옮기는 스케일)으로 4비트 KV 오차 완화, 어텐션 커널에서 역양자화해 메모리 대역 한계형으로

## 사례

### [InternLM/lmdeploy](../../analyses/InternLM__lmdeploy.md)

- 근거: [src/turbomind/kernels/attention/quantization.h · warp_stats, quantize](https://github.com/InternLM/lmdeploy/blob/3ce1cb114fb24ba0c591fc8264f6d3e66c50f3f2/src/turbomind/kernels/attention/quantization.h)
- 학습에 쓰는 법: 롤아웃 KV 를 저비트로 저장해 동시 샘플 수를 늘린다(보정 데이터 불필요한 온라인 방식)
- 함정: rintf(cvt.rni) 와 roundf(cvt.rzi(x+0.5)) 는 반올림 결과가 달라 참조와 비트 비교 시 맞춰야 한다(TM_ROUND_USE_CVT_RNI)

```
const float inv_q_max = fdividef(1.f, float((1 << n_bits) - 1));
const float scale     = ((float)stats[1] - (float)stats[0]) * inv_q_max;
param[s][0]           = (P)scale;
param[s][1]           = (P)stats[0];
if constexpr (kForceIntZeroPoint) {
    param[s][1] = (P)(rintf((float)stats[0] / scale) * scale);
```

### [alibaba/MNN](../../analyses/alibaba__MNN.md)

- 근거: [docs/transformers/llm.md · attention_mode](https://github.com/alibaba/MNN/blob/052fca7c26dc63138d83aabf77a94a99e4f4f4ae/docs/transformers/llm.md)
- 효과: claim: KV-INT8 은 짧은 문맥 prefill 이 5–14% 느려질 수 있음(Metal); source: docs/transformers/llm.md; conditions: Metal 백엔드, 양자화 KV는 융합 prefill에서 빠짐
- 학습에 쓰는 법: 긴 롤아웃의 트랜스포머 정책 추론에서 KV를 int8로 저장
- 함정: 양자화 KV를 켜면 Metal 융합 flash-attention 경로를 못 씀

```
attention_mode = flash_attention * 8 + kv_quant_mode   // 기본 8
0=不量化 1=Key int8 2=KV int8 3=Key TQ3 4=KV TQ3 5=Key TQ4 6=KV TQ4
```

### [mit-han-lab/omniserve](../../analyses/mit-han-lab__omniserve.md)

- 근거: [kernels/csrc/fused_attention/fused_attention_per_tensor/dense_attention/decoderMaskedMultiheadAttention.cu · decoderMaskedMultiheadAttention](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/fused_attention/fused_attention_per_tensor/dense_attention/decoderMaskedMultiheadAttention.cu), [README.md · SmoothAttention](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/README.md)
- 학습에 쓰는 법: 긴 문맥 정책 추론의 KV 메모리를 1/4 로

### [spcl/QuaRot](../../analyses/spcl__QuaRot.md)

- 근거: [quarot/transformers/kv_cache.py · MultiLayerPagedKVCache4Bit / asym_quantize_and_pack_i4](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/transformers/kv_cache.py), [quarot/kernels/flashinfer.cu · batch_decode_i4](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/kernels/flashinfer.cu)
- 학습에 쓰는 법: 긴 컨텍스트 정책(트랜스포머 정책)의 롤아웃 추론 메모리를 줄인다
- 함정: K 를 회전하면 q 에도 같은 회전을 적용해야 내적이 보존됨

```
head_dim if disable_quant else head_dim // 2,
dtype=torch.float16 if disable_quant else torch.uint8
q = matmul_had_cuda(q, dtype=self.hadamard_dtype)   # q 도 같은 회전으로 내적 불변
```

### [turboderp-org/exllamav3](../../analyses/turboderp-org__exllamav3.md)

- 근거: [exllamav3/exllamav3_ext/cache/q_cache_kernels.cuh · had_4_inreg, had_8_subgroup](https://github.com/turboderp-org/exllamav3/blob/896a4f1213ce48138cc5837a6417d41cf5d4bf33/exllamav3/exllamav3_ext/cache/q_cache_kernels.cuh)
- 학습에 쓰는 법: 긴 롤아웃의 KV·리플레이 상태 저장은 회전 후 저비트로 — 회전은 레지스터·셔플만으로
- 함정: 중점 격자((2q+1)/2^bits - 1)가 반올림 격자보다 MSE 약 5% 낮다는 주석
- 함정: 5비트처럼 2의 거듭제곱이 아닌 폭은 4비트+1비트 평면으로 나눠 워드 경계를 넘지 않게

```
had_4_inreg(v0, v1, v2, v3);
had_8_subgroup(v0, v1, v2, v3, lane);
constexpr float r32 = 0.17677669529663688110f;  // 1/sqrt(32)
```

