# deepseek-ai/open-infra-index
Table of contents of Open Source Week (2025-02), Day 6 inference system overview, inference engine release policy, and links to the Fire-Flyer (SC24) and ISCA25 papers. Detailed summary: [ref__deepseek-inference-system](ref__deepseek-inference-system.md).
- Operations: about 73.7k tok/s prefill input and about 14.8k tok/s decode output per H800 node. Of 608B input tokens in 24 hours, 342B (56.3%) hit the on-disk KV cache. Peak 278 nodes, average 226.75 nodes. Theoretical profit margin 545% over cost.
- Parallelism: prefill EP32/DP32 (4 nodes, 32 replicated experts), decode EP144/DP144 (18 nodes). Prefill alternates 2 microbatches; decode uses a 5-stage pipeline that splits attention into 2 stages.
- Precision: matrix multiplication and dispatch in FP8, MLA core and combine in BF16 (same as training).
- Three load balancers: prefill (core attention compute, input token count), decode (KV usage, request count), EP (minimize the maximum dispatch receive volume).
Source: https://github.com/deepseek-ai/open-infra-index/blob/56d86855fcf6e08fdfd45ce6280bd24322c93351/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md
