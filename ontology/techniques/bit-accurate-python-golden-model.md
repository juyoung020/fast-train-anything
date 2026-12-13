# Co-simulate with a bit-accurate reference model emulating RTL fixed-point ops with Python integers (`bit-accurate-python-golden-model`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Co-simulation with a bit-accurate reference model that mimics the RTL fixed-point arithmetic exactly in Python integers

## Cases

### [NawfalMotii79/PLFM_RADAR](../../analyses/NawfalMotii79__PLFM_RADAR.md)

- Evidence: [9_Firmware/9_2_FPGA/tb/cosim/fpga_model.py · SignalChain](https://github.com/NawfalMotii79/PLFM_RADAR/blob/58fb4d5d6c4247c0a41ebe2b40e347c798af519e/9_Firmware/9_2_FPGA/tb/cosim/fpga_model.py), [9_Firmware/9_2_FPGA/tb/cosim/compare.py · main](https://github.com/NawfalMotii79/PLFM_RADAR/blob/58fb4d5d6c4247c0a41ebe2b40e347c798af519e/9_Firmware/9_2_FPGA/tb/cosim/compare.py)
- Use in training: Reproduce the golden model of a GPU-ported kernel with the original operation order and precision, and compare non-deterministic elements (random numbers, delays) separately with statistical metrics.
- Pitfalls: Because of the NCO's LFSR phase dithering and CDC delay, the DDC is compared not bit-exactly but with correlation/RMS thresholds + automatic cross-correlation alignment

```
Mirrors the RTL fixed-point arithmetic exactly:
  NCO -> Mixer -> CIC -> FIR -> Matched Filter -> Range Decimation -> Doppler
All operations use Python integers to match Verilog's exact bit-level behavior.
```

