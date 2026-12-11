# NawfalMotii79/PLFM_RADAR 분석

## 개요
AERIS-10 10.5 GHz PLFM 위상배열 레이더: 회로도, openEMS 안테나 시뮬, STM32 펌웨어, Xilinx FPGA 신호처리(DDC→CIC→FIR→정합필터→거리 축소→도플러→CFAR), GUI. relevance: partial(검증 방법만).

## 기법
- **비트 정확 파이썬 골든 모델** (`tb/cosim/fpga_model.py` `SignalChain`): sign_extend/saturate 등 정수 연산으로 RTL 재현. `compare.py`는 LFSR 디더·CDC 지연 때문에 상관·RMS 임계 + 교차상관 정렬.
- **반복 나비 FFT** (`fft_engine.v`): 4사이클 파이프라인, 1/4파 트위들 ROM, 시프트 인덱스, XPM BRAM / 시뮬용 행동 모델 분기.
- **형식 검증** (`formal/*.sby`): CDC 핸드셰이크, 도플러, 모드 제어기, 거리 축소기.

## 출처
- https://github.com/NawfalMotii79/PLFM_RADAR/blob/58fb4d5d6c4247c0a41ebe2b40e347c798af519e/9_Firmware/9_2_FPGA/tb/cosim/fpga_model.py
- https://github.com/NawfalMotii79/PLFM_RADAR/blob/58fb4d5d6c4247c0a41ebe2b40e347c798af519e/9_Firmware/9_2_FPGA/tb/cosim/compare.py
- https://github.com/NawfalMotii79/PLFM_RADAR/blob/58fb4d5d6c4247c0a41ebe2b40e347c798af519e/9_Firmware/9_2_FPGA/fft_engine.v
