# 16칸 역양자화 표를 레인별 레지스터에 두고 __shfl_sync 로 조회 (`warp-shuffle-register-lut`)

- 분류: `registers-occupancy`
- 병목: `cache-miss`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [bitsandbytes-foundation/bitsandbytes](../../analyses/bitsandbytes-foundation__bitsandbytes.md)

- 근거: [csrc/gemm_4bit_sm80.cu · gemm_4bit_sm80_m16n8k16 (dequant_byte)](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/csrc/gemm_4bit_sm80.cu)
- 학습에 쓰는 법: 작은 조회표(코드북·활성 근사)는 공유메모리 대신 워프 셔플로 읽어 뱅크 충돌·L1 경쟁을 없앤다
- 함정: 중심값×스케일을 fp32 로 곱한 뒤 한 번만 bf16 반올림(이중 반올림 방지)

```
const float my_lut_f32 = (lane_id < 16) ? lut[lane_id] : 0.0f;
const float hi = __shfl_sync(0xffffffff, my_lut_f32, byte >> 4);
const float lo = __shfl_sync(0xffffffff, my_lut_f32, byte & 0x0f);
const auto dq = make_vec2<T>(hi * scale_f, lo * scale_f);
```

