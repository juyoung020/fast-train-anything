# thinking-machines-lab/batch_invariant_ops

- URL: https://github.com/thinking-machines-lab/batch_invariant_ops
- commit: `f22b1fbe534b1fe045080f44a970a441caaf3c4f`
- relevance: core

## 개요

배치 크기와 무관하게 비트 같은 결과를 내는 mm/addmm/log_softmax/mean Triton 커널을 torch.library 로 aten 에 바꿔 끼움. vLLM 결정적 추론(1000개 중 고유 1개)과 '진짜 on-policy RL'(샘플러·학습기 KL 0)의 기반.

## 속도 주장

| 인용 | 하드웨어 | 규모 | 값 |
|---|---|---|---|
| vLLM default 26 / Unoptimized deterministic vLLM 55 / + Improved attention kernel 42 | GPU 1개 | Qwen3-8B, 요청 1000개, 출력 90-110 토큰 | 42 s |

## 기법

### batch-invariant-kernels — 배치 불변 커널 — 축소 순서가 배치 크기에 따라 바뀌지 않도록 split-K/stream-K 금지, 한 가지 타일 설정(bf16 128x128x64, GROUP_M 8, 3단, 8워프)을 모든 모양에 고정

- 분류 `verification`, 병목 correctness-risk, numerical-drift
- 근거: [batch_invariant_ops/batch_invariant_ops.py · matmul_kernel_persistent / matmul_persistent configs / enable_batch_invariant_mode (torch.library.Library('aten','IMPL'))](https://github.com/thinking-machines-lab/batch_invariant_ops/blob/f22b1fbe534b1fe045080f44a970a441caaf3c4f/batch_invariant_ops/batch_invariant_ops.py)

```
_batch_invariant_LIB = torch.library.Library("aten", "IMPL")
_batch_invariant_LIB.impl("aten::mm", mm_batch_invariant, dispatch_key)
for tile_id in tl.range(start_pid, num_tiles, NUM_SMS, flatten=True):
```
- 효과: cuBLAS 대비 약 20% 느림; 1000개 완성 중 고유 80개→1개 (Qwen3-235B, 온도 0)
- 함정: RMSNorm 은 작은 배치용 split reduction 을 쓰면 깨짐
- 함정: 어텐션은 KV 캐시·페이지 테이블을 커널 전에 갱신해야
- 학습에 쓰는 법: RL 에서 샘플러와 학습기 로그확률을 비트 일치시켜 중요도 가중치 없이 on-policy 유지; 회귀 테스트 재현성.

### fixed-split-size-kv-decode — split-KV 디코딩에서 분할 개수 대신 분할 크기를 고정(예 KV 1000 → 256×3 + 232)

- 분류 `attention-kernels`, 병목 correctness-risk
- 근거: [batch_invariant_ops/batch_invariant_ops.py · get_batch_invariant_attention_block_size](https://github.com/thinking-machines-lab/batch_invariant_ops/blob/f22b1fbe534b1fe045080f44a970a441caaf3c4f/batch_invariant_ops/batch_invariant_ops.py)
- 근거: [https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/ · Attention / fixed split-size](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)
- 학습에 쓰는 법: 결정적 디코딩이 필요한 평가·RL 롤아웃.

### persistent-tile-scheduler — SM 수만큼만 프로그램을 띄우고 타일을 NUM_SMS 간격으로 도는 영속 matmul + GROUP_M 스위즐

- 분류 `kernel-structure`, 병목 launch-overhead, cache-miss
- 근거: [batch_invariant_ops/batch_invariant_ops.py · _compute_pid / matmul_kernel_persistent](https://github.com/thinking-machines-lab/batch_invariant_ops/blob/f22b1fbe534b1fe045080f44a970a441caaf3c4f/batch_invariant_ops/batch_invariant_ops.py)
- 학습에 쓰는 법: 타일 순서를 고정해 결정성과 L2 재사용을 함께.

## 검증

- bit-determinism: test_batch_invariance.py — mm(a[:1], b) 와 mm(a, b)[:1] 차이가 정확히 0 인지

## 측정 방법

- deterministic_vllm_inference.py: 같은 프롬프트 1000번, 고유 출력 수 세기

## 반면교사

- '동시성+부동소수점'만 탓하기 — 실제 원인은 서버 부하에 따라 바뀌는 배치 크기(배치 불변성 결여) (https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)

