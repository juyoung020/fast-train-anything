# Fire-Flyer AI-HPC (SC24, arXiv 2408.14158)
Source: https://arxiv.org/abs/2408.14158
- 10,000 PCIe A100s. GEMM performance 83% of DGX-A100 (80% in the text), node price 60%, power 2,500 W vs 4,200 W (−40%), price-performance 1.38.
- A two-layer fat tree of 200 Gbps IB (QM8700 40 ports), two zones of about 600 nodes each, one cross-zone job at a time.
- **HFReduce**: GDRCopy D2H → reduction inside the CPU node → inter-node allreduce over IB. At 186 MiB, 6.3~8.1 GB/s vs NCCL 1.6~4.8 GB/s, and >10 GB/s with NVLink. Theory 13.3, in practice 12 GB/s, memory traffic 24x the data, host bandwidth 320 GB/s. GDRCopy reads host memory about 1/3 as much as MemCpyAsync.
- HaiScale: LLaMa-13B 64→512 GPUs 91%, DeepSeekMoE-16B 40→640 GPUs 76.14% (92.92% at 320), GPT2-M FSDP 95%.
- 3FS: theoretical 9 TB/s (360×200G), measured 8 TB/s, 2,880 NVMe, 20 PiB+. Checkpoints >10 GiB/s per node, a few seconds, every 5 minutes.
- Failures: Xid 74 (NVLink) 42.57%, Xid 43 33.48%, ECC about 2%, IB link flash 30%.
- Stabilization: weekly validators (memory, GEMM, allreduce), static routing, traffic isolation with IB SL/VL, DCQCN off, PCIe Relaxed Ordering.
