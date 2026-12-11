# RTL 고정소수점 연산을 파이썬 정수로 그대로 흉내 낸 비트 정확 참조 모델로 공동 시뮬레이션 (`bit-accurate-python-golden-model`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NawfalMotii79/PLFM_RADAR](../../analyses/NawfalMotii79__PLFM_RADAR.md)

- 근거: [9_Firmware/9_2_FPGA/tb/cosim/fpga_model.py · SignalChain](https://github.com/NawfalMotii79/PLFM_RADAR/blob/58fb4d5d6c4247c0a41ebe2b40e347c798af519e/9_Firmware/9_2_FPGA/tb/cosim/fpga_model.py), [9_Firmware/9_2_FPGA/tb/cosim/compare.py · main](https://github.com/NawfalMotii79/PLFM_RADAR/blob/58fb4d5d6c4247c0a41ebe2b40e347c798af519e/9_Firmware/9_2_FPGA/tb/cosim/compare.py)
- 학습에 쓰는 법: GPU 포팅 커널의 정답 모델을 원본 연산 순서·정밀도 그대로 재현해 두고, 비결정 요소(난수·지연)는 통계 지표로 별도 비교.
- 함정: NCO의 LFSR 위상 디더링·CDC 지연 때문에 DDC는 비트 일치가 아니라 상관·RMS 임계값 + 교차상관 자동 정렬로 비교

```
Mirrors the RTL fixed-point arithmetic exactly:
  NCO -> Mixer -> CIC -> FIR -> Matched Filter -> Range Decimation -> Doppler
All operations use Python integers to match Verilog's exact bit-level behavior.
```

