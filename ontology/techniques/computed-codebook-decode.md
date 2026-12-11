# 트렐리스 양자화 코드북 값을 메모리 표 대신 정수 곱셈 해시 + LOP3(fp16 비트 패턴) 또는 dp4a 바이트합으로 3명령 안에 계산 (`computed-codebook-decode`)

- 분류: `quantization`
- 병목: `cache-miss`, `instruction-throughput`, `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [turboderp-org/exllamav3](../../analyses/turboderp-org__exllamav3.md)

- 근거: [exllamav3/exllamav3_ext/quant/codebook.cuh · decode_3inst, decode_mul1_product_2, EXL3_CB_LOP3](https://github.com/turboderp-org/exllamav3/blob/896a4f1213ce48138cc5837a6417d41cf5d4bf33/exllamav3/exllamav3_ext/quant/codebook.cuh)
- 학습에 쓰는 법: 표 조회가 많은 커널(코드북·보간 표)은 표를 공식으로 바꿀 수 있는지 본다 — 메모리 대신 ALU 를 쓴다
- 함정: 컴파일러·세대에 따라 최적 명령이 뒤집힌다 — sm_86 에서 강제 MAD 가 예전엔 빨랐지만 CUDA 13.2 에선 일반 곱셈이 약 4% 빠르다는 주석(훅으로 남겨 둠)
- 함정: vabsdiff4 는 Blackwell 에서 에뮬레이션이라 dp4a 로 바꿈(비트 동일 확인)

```
// Turns a 16-bit codebook index product into fp16 bit patterns: (x & 0x8fff8fff) ^ 0x3b603b60
#define EXL3_CB_LOP3(x) asm ("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x))
x *= 0x83DCD12Du;
uint32_t sum = __dp4a(x, 0x01010101u, acc);   // acc = 0x6400 -> 1024.0
return __hfma(h.as_half, k_inv_h, k_bias_h);
```

