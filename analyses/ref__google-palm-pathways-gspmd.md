# Reference document: PaLM · Pathways · GSPMD
Source: https://arxiv.org/abs/2204.02311, https://arxiv.org/abs/2203.12533, https://arxiv.org/abs/2105.04663
- PaLM 540B: 6144 TPU v4 / 2 pods, "12-way model parallelism and 256-way fully sharded data parallelism" on 3072 chips per pod, 2-way DP between pods (Pathways). About 1.3 GB of gradients per host pair per step, a total "81 Tbps" burst → DCN congestion eased with small chunks and multiple flows.
- MFU 46.2%, HFU 57.8% (compared with GPT-3 21.3%, Gopher 32.5%, MT-NLG 30.2%).
- Parallel attention + MLP block "roughly 15% faster training speed at large scales".
- Bit determinism: identical when restarting from any checkpoint. On a loss spike, restart from about 100 steps earlier + skip 200~500 batches.
- Pathways: asynchronous distributed dataflow, gang scheduling, "~100% accelerator utilization" on 2048-TPU SPMD, similar throughput with a 16-stage pipeline.
- GSPMD: annotation-based automatic partitioning, "50% to 62% compute utilization on up to 2048 Cloud TPUv3 cores", up to 1 trillion parameters.
Connected techniques: pod-level-dp-chunked-dcn-flows, parallel-transformer-block, restart-before-spike-skip-batches, bit-determinism-test, single-controller-async-dataflow, annotation-driven-spmd-partitioning
