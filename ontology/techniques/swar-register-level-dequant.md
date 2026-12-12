# uint32 한 개에 바이트 4개를 담아 마스크(0x0F0F0F0F)·시프트로 니블을 펴고 (`swar-register-level-dequant`)

- 분류: `quantization`
- 병목: `instruction-throughput`
- 사용 저장소: 1개

다른 이름: uint32 한 개에 바이트 4개를 담아 마스크(0x0F0F0F0F)·시프트로 니블을 펴고, 스칼라 정수 곱 1회로 4바이트에 스케일·__vadd4 로 영점을 한꺼번에(SIMD within a register)

## 사례

### [mit-han-lab/omniserve](../../analyses/mit-han-lab__omniserve.md)

- 근거: [kernels/csrc/qgemm/w4a8_per_group/gemm_cuda.cu · share_to_reg_one_stage_B](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/qgemm/w4a8_per_group/gemm_cuda.cu)
- 학습에 쓰는 법: 작은 정수 여러 개를 한 레지스터에서 동시에 처리해 정수 변환·곱 명령 수를 1/4 로
- 함정: 니블 x 스케일이 바이트를 넘으면 옆 바이트로 자리올림이 번짐 — 2단계 양자화로 범위 보장이 전제
- 함정: 가중치 순서를 계산 순서에 맞춰 미리 재배열(compute-aware reordering)해야 함

```
uint32_t loaded_0 = loaded.x & 0x0F0F0F0F;
uint32_t loaded_4 = (loaded.x & 0xF0F0F0F0) >> 4;
uint32_t scale_0 = packed_scales & 0xFF;
uint32_t zero_point_0 = __byte_perm(packed_zeros, 0, 0x00000000);
uint32_t ptr_0 = loaded_0 * scale_0;      // 바이트 4개에 동시에 곱(자리올림 없음 전제)
ptr[0] = __vadd4(ptr_0, zero_point_0);
```

