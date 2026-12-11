# 양자화(q4/q8/fp8) KV 캐시에 대해 Q 를 int8 로 양자화해 KQ 를 정수 내적, 온라인 softmax 를 레지스터에서 (`quantized-kv-flash-decode`)

- 분류: `attention-kernels`
- 병목: `kv-cache-memory`, `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [ggml-org/llama.cpp](../../analyses/ggml-org__llama.cpp.md)

- 근거: [ggml/src/ggml-cuda/fattn-vec.cuh · flash_attn_ext_vec (Q_i32, Q_ds, KQ_max, KQ_sum)](https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/ggml/src/ggml-cuda/fattn-vec.cuh)
- 학습에 쓰는 법: 긴 문맥 평가에서 KV 를 저비트로 저장하고 디코드 커널 안에서 역양자화 없이 정수 내적한다
- 함정: K 형식마다 스레드 수(nthreads_KQ)를 다르게 잡는다 — f16 은 128/cpy_nb, 양자화는 2~32

```
half2  Q_reg[ncols][(D/2)/nthreads_KQ];
int    Q_i32[ncols][...];
float2  Q_ds[ncols][...];
float KQ_max[ncols]; float KQ_sum[ncols];
```

