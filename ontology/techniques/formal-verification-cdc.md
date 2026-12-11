# SymbiYosys 형식 검증으로 클록 도메인 교차·제어 FSM 속성 증명 (`formal-verification-cdc`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NawfalMotii79/PLFM_RADAR](../../analyses/NawfalMotii79__PLFM_RADAR.md)

- 근거: [9_Firmware/9_2_FPGA/formal/fv_cdc_handshake.sby · fv_cdc_handshake](https://github.com/NawfalMotii79/PLFM_RADAR/blob/58fb4d5d6c4247c0a41ebe2b40e347c798af519e/9_Firmware/9_2_FPGA/formal/fv_cdc_handshake.sby), [9_Firmware/9_2_FPGA/formal/fv_doppler_processor.v · fv_doppler_processor](https://github.com/NawfalMotii79/PLFM_RADAR/blob/58fb4d5d6c4247c0a41ebe2b40e347c798af519e/9_Firmware/9_2_FPGA/formal/fv_doppler_processor.v)
- 학습에 쓰는 법: 비동기 파이프라인(수집·학습 스레드 핸드셰이크) 같은 동시성 로직은 테스트보다 속성 검증이 효과적이라는 참고.

