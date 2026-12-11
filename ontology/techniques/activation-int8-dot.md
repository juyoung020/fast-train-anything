# 활성값을 블록(32개)마다 즉석 int8 양자화(q8_1 = 스케일 d 와 d*합)한 뒤 양자화 가중치와 정수 내적(dp4a, int8 MMA, vdotq) (`activation-int8-dot`)

- 분류: `quantization`
- 병목: `instruction-throughput`, `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [ggml-org/llama.cpp](../../analyses/ggml-org__llama.cpp.md)

- 근거: [ggml/src/ggml-cuda/quantize.cu · quantize_q8_1](https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/ggml/src/ggml-cuda/quantize.cu), [ggml/src/ggml-cuda/vecdotq.cuh · vec_dot_q4_0_q8_1_impl](https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/ggml/src/ggml-cuda/vecdotq.cuh), [ggml/src/ggml-cpu/arch/arm/quants.c · ggml_vec_dot_q4_0_q8_0](https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/ggml/src/ggml-cpu/arch/arm/quants.c)
- 학습에 쓰는 법: 양자화 정책을 CPU·엣지에서 롤아웃할 때 역양자화 대신 활성까지 int8 로 바꿔 정수 내적으로 계산한다
- 함정: 활성 양자화 오차가 더해진다 — fp16 경로(cuBLAS)로 폴백할 조건을 둔다
- 함정: 니블 두 개를 0x0F0F0F0F 마스크로 꺼내면 int8 4개가 한 레지스터에 바로 들어가 dp4a 한 번에 곱해진다

```
const int vi0 = (v[i] >> 0) & 0x0F0F0F0F;
const int vi1 = (v[i] >> 4) & 0x0F0F0F0F;
sumi = ggml_cuda_dp4a(vi0, u[2*i+0], sumi);
sumi = ggml_cuda_dp4a(vi1, u[2*i+1], sumi);
...
// second part effectively subtracts 8 from each quant value
return d4 * (sumi * ds8f.x - (8*vdr/QI4_0) * ds8f.y);
```

