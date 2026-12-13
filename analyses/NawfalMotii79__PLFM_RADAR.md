# NawfalMotii79/PLFM_RADAR analysis

## Overview
AERIS-10 10.5 GHz PLFM phased-array radar: schematics, openEMS antenna simulation, STM32 firmware, Xilinx FPGA signal processing (DDC→CIC→FIR→matched filter→range decimation→Doppler→CFAR), GUI. relevance: partial (verification methods only).

## Techniques
- **Bit-exact Python golden model** (`tb/cosim/fpga_model.py` `SignalChain`): reproduces the RTL with integer operations such as sign_extend/saturate. Because of LFSR dither and CDC delay, `compare.py` uses correlation and RMS thresholds + cross-correlation alignment.
- **Iterative butterfly FFT** (`fft_engine.v`): 4-cycle pipeline, quarter-wave twiddle ROM, shifted index, XPM BRAM / behavioral model branch for simulation.
- **Formal verification** (`formal/*.sby`): CDC handshake, Doppler, mode controller, range decimator.

## Sources
- https://github.com/NawfalMotii79/PLFM_RADAR/blob/58fb4d5d6c4247c0a41ebe2b40e347c798af519e/9_Firmware/9_2_FPGA/tb/cosim/fpga_model.py
- https://github.com/NawfalMotii79/PLFM_RADAR/blob/58fb4d5d6c4247c0a41ebe2b40e347c798af519e/9_Firmware/9_2_FPGA/tb/cosim/compare.py
- https://github.com/NawfalMotii79/PLFM_RADAR/blob/58fb4d5d6c4247c0a41ebe2b40e347c798af519e/9_Firmware/9_2_FPGA/fft_engine.v
