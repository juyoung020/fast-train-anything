# uint8→fp16 은 __byte_perm 으로 0x64 지수 바이트를 붙이고 1024 빼기, uint8→fp32 는 0x47(32768) 매직, int4 는 lop3 (`lop3-magic-number-dequant`)

- 분류: `quantization`
- 병목: `compute-bound`, `instruction-throughput`, `memory-bandwidth`
- 사용 저장소: 4개

다른 이름: GPU 에서 int2 16개를 lop3(0x03030303 마스크)로 int8 로 풀고 __vsubss4 로 -2 영점, __dp4a 로 INT8 내적 / INT4→FP16 역양자화를 lop3 + 지수부 매직넘버(0x6400)로 레지스터 안에서 / int4/int8 → fp16/bf16 변환을 LOP3·PRMT 와 지수 비트 매직 넘버로 몇 개 명령에 / uint8→fp16 은 __byte_perm 으로 0x64 지수 바이트를 붙이고 1024 빼기, uint8→fp32 는 0x47(32768) 매직, int4 는 lop3

## 사례

### [IST-DASLab/marlin](../../analyses/IST-DASLab__marlin.md)

- 근거: [marlin/marlin_cuda_kernel.cu · dequant](https://github.com/IST-DASLab/marlin/blob/1f25790bdd49fba53106164a24666dade68d7c90/marlin/marlin_cuda_kernel.cu), [marlin/marlin_cuda_kernel.cu · lop3](https://github.com/IST-DASLab/marlin/blob/1f25790bdd49fba53106164a24666dade68d7c90/marlin/marlin_cuda_kernel.cu)
- 학습에 쓰는 법: 저비트 가중치를 쓰는 롤아웃 정책 추론·QLoRA 순전파에서 역양자화 비용을 정수 변환 명령 없이 2~3개 명령으로 줄인다
- 함정: 컴파일러가 (a & b) | c 를 LOP3 하나로 못 묶는 경우가 있어 인라인 PTX로 강제
- 함정: 대칭 영점(-8)을 SUB/ADD 상수에 접어 넣었으므로 비대칭 양자화엔 상수가 달라짐

```
const int LO = 0x000f000f; const int HI = 0x00f000f0; const int EX = 0x64006400;
int lo = lop3<(0xf0 & 0xcc) | 0xaa>(q, LO, EX);
int hi = lop3<(0xf0 & 0xcc) | 0xaa>(q, HI, EX);
// We want signed int4 outputs, hence we fuse the `-8` symmetric zero point directly into `SUB` and `ADD`.
const int SUB = 0x64086408; const int MUL = 0x2c002c00; const int ADD = 0xd480d480;
frag_b[0] = __hsub2(lo, SUB); frag_b[1] = __hfma2(hi, MUL, ADD);
```

### [InternLM/lmdeploy](../../analyses/InternLM__lmdeploy.md)

- 근거: [src/turbomind/kernels/attention/quantization.h · ConvertKvCache (f16_magic, f32_magic)](https://github.com/InternLM/lmdeploy/blob/3ce1cb114fb24ba0c591fc8264f6d3e66c50f3f2/src/turbomind/kernels/attention/quantization.h)
- 학습에 쓰는 법: 정수→부동 변환을 PRMT 한 번 + 빼기 한 번으로

```
static constexpr uint32_t f16_magic = 0x64000000;
// (1 + x/2^10) * 2^(e-15) -> e-15=10 -> e=25=16+8+1 -> 01100100b -> 0x64
dst[0] = __byte_perm((uint32_t&)src, f16_magic, 0x7170);
dst[1] = __byte_perm((uint32_t&)src, f16_magic, 0x7372);
```

### [microsoft/BitNet](../../analyses/microsoft__BitNet.md)

- 근거: [gpu/bitnet_kernels/bitnet_kernels.h · decode_i2s_to_i8s / ladder_int8xint2_kernel](https://github.com/microsoft/BitNet/blob/0b341e582afbf9e1011f24744b554c96a3477eb5/gpu/bitnet_kernels/bitnet_kernels.h)
- 학습에 쓰는 법: GPU 저비트 정책 추론에서 정수 경로(dp4a)만으로 GEMV
- 함정: 가중치를 {e0,e4,e8,e12,...} 순서로 미리 섞어(pack_weight.py) lop3 한 번에 4개씩 바이트 경계에 오게 함
- 함정: 모양별 템플릿 인스턴스 하드코딩(bitlinear_int8xint2 의 if 사슬) — 새 모델은 추가 필요

```
static constexpr uint immLut = (0xf0 & 0xcc) | 0xaa;
static constexpr uint BOTTOM_MASK = 0x03030303;
i8s[i] = __vsubss4(i8s[i], 0x02020202);
in_thread_C_local[0] = __dp4a(*(int *)&A_local[...], *(int *)&B_decode_local[...], in_thread_C_local[0]);
```

### [vllm-project/vllm](../../analyses/vllm-project__vllm.md)

- 근거: [csrc/quantization/marlin/dequant.h · dequant<half2, kU4B8, false>](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/csrc/quantization/marlin/dequant.h)
- 학습에 쓰는 법: 양자화 정책 추론(롤아웃)에서 역양자화가 메모리 대역폭을 갉아먹지 않게 정수→부동 변환을 비트 연산으로 한다
- 함정: 대칭 영점(-8)을 SUB·ADD 상수에 접어 넣어야 추가 명령이 안 생긴다
- 함정: 가중치를 미리 인터리브 순서로 재배치(repack)해야 레지스터 하나에서 4개 값이 바로 나온다

```
const int LO = 0x000f000f; const int HI = 0x00f000f0;
const int EX = 0x64006400;
int lo = lop3<(0xf0 & 0xcc) | 0xaa>(q, LO, EX);
int hi = lop3<(0xf0 & 0xcc) | 0xaa>(q, HI, EX);
const int SUB = 0x64086408; const int MUL = 0x2c002c00; const int ADD = 0xd480d480;
frag_b[0] = __hsub2(lo, SUB);
frag_b[1] = __hfma2(hi, MUL, ADD);
```

