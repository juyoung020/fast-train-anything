# int4/int8 → fp16/bf16 변환을 LOP3·PRMT 와 지수 비트 매직 넘버로 몇 개 명령에 (`lop3-magic-number-dequant`)

- 분류: `quantization`
- 병목: `compute-bound`, `instruction-throughput`, `memory-bandwidth`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: INT4→FP16 역양자화를 lop3 + 지수부 매직넘버(0x6400)로 레지스터 안에서 / int4/int8 → fp16/bf16 변환을 LOP3·PRMT 와 지수 비트 매직 넘버로 몇 개 명령에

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

