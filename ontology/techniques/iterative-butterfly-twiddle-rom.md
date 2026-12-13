# Single-butterfly iterative FFT + quarter-wave twiddle ROM + power-of-two strides as shifts (`iterative-butterfly-twiddle-rom`)

- Category: `memory-layout`
- Bottleneck: `instruction-throughput`, `memory-capacity`
- Repositories: 1

## Cases

### [NawfalMotii79/PLFM_RADAR](../../analyses/NawfalMotii79__PLFM_RADAR.md)

- Evidence: [9_Firmware/9_2_FPGA/fft_engine.v · fft_engine](https://github.com/NawfalMotii79/PLFM_RADAR/blob/58fb4d5d6c4247c0a41ebe2b40e347c798af519e/9_Firmware/9_2_FPGA/fft_engine.v)
- Use in training: Symmetry cuts the table size to 1/4 and power-of-two indexing uses shifts instead of multiplies - the same principle saves GPU table interpolation and constant memory.

```
Iterative single-butterfly architecture with quarter-wave twiddle ROM.
Twiddle index computed via barrel shift (idx << (LOG2N-1-stage)) instead
of general multiply, since the stride is always a power of 2.
```

