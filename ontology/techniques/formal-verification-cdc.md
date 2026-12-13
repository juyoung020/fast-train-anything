# Prove clock-domain-crossing and control-FSM properties with SymbiYosys formal verification (`formal-verification-cdc`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 1

## Cases

### [NawfalMotii79/PLFM_RADAR](../../analyses/NawfalMotii79__PLFM_RADAR.md)

- Evidence: [9_Firmware/9_2_FPGA/formal/fv_cdc_handshake.sby · fv_cdc_handshake](https://github.com/NawfalMotii79/PLFM_RADAR/blob/58fb4d5d6c4247c0a41ebe2b40e347c798af519e/9_Firmware/9_2_FPGA/formal/fv_cdc_handshake.sby), [9_Firmware/9_2_FPGA/formal/fv_doppler_processor.v · fv_doppler_processor](https://github.com/NawfalMotii79/PLFM_RADAR/blob/58fb4d5d6c4247c0a41ebe2b40e347c798af519e/9_Firmware/9_2_FPGA/formal/fv_doppler_processor.v)
- Use in training: A reference that concurrency logic such as asynchronous pipelines (collector/learner thread handshakes) is better covered by property verification than by tests.

