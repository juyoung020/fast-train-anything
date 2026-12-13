# deepseek-ai/profile-data
PyTorch Profiler traces of V3/R1 training (EP64 TP1 4K, DualPipe chunk pairs, 4 MoE layers), prefill (EP32, 4K, 16K tokens per GPU), and decode (EP128, 128 requests per GPU).
- dual-microbatch-comm-overlap: hides all-to-all behind the other microbatch's compute with 2 microbatches. Prefill splits the attention load equally between the two microbatches (even splitting the same prompt). Decode returns all SMs after issuing RDMA and waits for completion after compute finishes (DeepEP low-latency kernel).
- Caveats: simulates perfectly balanced routing, excludes PP communication.
Source: https://github.com/deepseek-ai/profile-data/blob/449602428a1b023acb8a505d4f34fef536535db6/README.md
