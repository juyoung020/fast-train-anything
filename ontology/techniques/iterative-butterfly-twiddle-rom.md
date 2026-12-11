# 단일 나비 반복 FFT + 1/4파 트위들 ROM + 2의 거듭제곱 보폭을 시프트로 (`iterative-butterfly-twiddle-rom`)

- 분류: `memory-layout`
- 병목: `instruction-throughput`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NawfalMotii79/PLFM_RADAR](../../analyses/NawfalMotii79__PLFM_RADAR.md)

- 근거: [9_Firmware/9_2_FPGA/fft_engine.v · fft_engine](https://github.com/NawfalMotii79/PLFM_RADAR/blob/58fb4d5d6c4247c0a41ebe2b40e347c798af519e/9_Firmware/9_2_FPGA/fft_engine.v)
- 학습에 쓰는 법: 대칭성으로 테이블 크기를 1/4로 줄이고 2의 거듭제곱 인덱싱은 곱 대신 시프트 — GPU 테이블 보간·상수 메모리 절약에도 같은 원리.

```
Iterative single-butterfly architecture with quarter-wave twiddle ROM.
Twiddle index computed via barrel shift (idx << (LOG2N-1-stage)) instead
of general multiply, since the stride is always a power of 2.
```

