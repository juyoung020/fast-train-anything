# DeepSeek inference system (Day 6 overview + DeepInfer deployment Q&A)
Source: https://github.com/deepseek-ai/open-infra-index/blob/56d86855fcf6e08fdfd45ce6280bd24322c93351/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md, https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/doc/inference_deployment_qa.md
## V3/R1 (2025-02)
- 8 of 256 experts active → a large batch is needed → cross-node EP. Prefill EP32/DP32, decode EP144/DP144. PD separation.
- Dual microbatches (prefill); decode uses a 5-stage pipeline with attention split in two.
- Per node: prefill 73.7k / decode 14.8k tok/s, disk KV hit rate 56.3%, average output 20~22 tok/s, average KV length 4,989.
- Day/night node reallocation (nights go to training).
## V4.1-Flash (2026-11, DeepInfer)
- E/P/D separation + storage nodes. Prefill uses the smallest EP that HBM allows (2~8), decode the largest (Wide-EP 64~128).
- EPLB 4/100/1,000 (prefill), 1/1,000/10,000 (decode), moe_lb 1.045~1.090.
- KV: a dedicated 3FS cluster (every prefill hits every prefix → prefix-aware routing is unnecessary), 10+2 EC, restored from 10 of 11 responses, about 14.4 TB per GPU, 20×30.73TB SSD per server, 40 GB/s reads.
- Hash-chain prefix matching touches only metadata, KV fetch runs in a separate process, and swap-in uses GDR (no SMs) overlapped per layer.
- SWA bounded replay, confidence-based variable verification (+4~7% operating point), a zero-overhead scheduler, asynchronous compilation for structured output.
- Failures: re-decide the EP size from the number of remaining healthy GPUs, and on termination notice, after a 1-minute grace period migrate requests + KV to another engine.
