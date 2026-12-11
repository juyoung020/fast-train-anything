# 시퀀스 축을 GPU에 나누고 링 어텐션식으로 KV를 교환하는 문맥 병렬(CP) (`context-parallelism`)

- 분류: `parallelism-model`
- 병목: `activation-memory`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [pytorch/torchtitan](../../analyses/pytorch__torchtitan.md)

- 근거: [torchtitan/distributed/context_parallel.py · context parallel setup](https://github.com/pytorch/torchtitan/blob/e5d06e9546f3abb5ed807706765b902e0e568fd8/torchtitan/distributed/context_parallel.py)
- 효과: claim: CP 8로 seq 262,144까지(548 TPS/GPU, 84.5 GiB); source: docs/benchmarks/llama3_h100_202412_torchtitan.md; conditions: Llama 3.1 8B, 8xH100
- 학습에 쓰는 법: 긴 시퀀스(긴 에피소드 트랜스포머 정책 등)에서 메모리 한계를 넘길 때.
- 함정: 시퀀스가 길수록 TPS/GPU 급감 — 긴 문맥 필요할 때만.

