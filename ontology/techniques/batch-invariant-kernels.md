# 배치 불변 커널 — 축소 순서가 배치 크기에 따라 바뀌지 않도록 split-K/stream-K 금지, 한 가지 타일 설정(bf16 128x128x64, GROUP_M 8, 3단, 8워프)을 모든 모양에 고정 (`batch-invariant-kernels`)

- 분류: `verification`
- 병목: `correctness-risk`, `numerical-drift`
- 사용 저장소: 2개

다른 이름: 배치 구성과 무관하게 같은 입력이면 같은 출력(커널 리덕션 순서 고정), 고정 seq_seed 로 결정적 샘플링 / 배치 불변 커널 — 축소 순서가 배치 크기에 따라 바뀌지 않도록 split-K/stream-K 금지, 한 가지 타일 설정(bf16 128x128x64, GROUP_M 8, 3단, 8워프)을 모든 모양에 고정

## 사례

### [deepseek-ai/DeepInfer](../../analyses/deepseek-ai__DeepInfer.md)

- 근거: [tests/models/test_batch_invariant.py · test_batch_invariant](https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/tests/models/test_batch_invariant.py), [README.md · DEEPINFER_BATCH_INVARIANT=1](https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/README.md)
- 학습에 쓰는 법: RL 에서 롤아웃 엔진과 학습 엔진의 logprob 불일치(off-policy 오차)를 줄인다.
- 함정: MTP varlen(가변 길이 검증)은 꺼야 결정적.

### [thinking-machines-lab/batch_invariant_ops](../../analyses/thinking-machines-lab__batch_invariant_ops.md)

- 근거: [batch_invariant_ops/batch_invariant_ops.py · matmul_kernel_persistent / matmul_persistent configs / enable_batch_invariant_mode (torch.library.Library('aten','IMPL'))](https://github.com/thinking-machines-lab/batch_invariant_ops/blob/f22b1fbe534b1fe045080f44a970a441caaf3c4f/batch_invariant_ops/batch_invariant_ops.py)
- 효과: claim: cuBLAS 대비 약 20% 느림; 1000개 완성 중 고유 80개→1개; source: https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/; conditions: Qwen3-235B, 온도 0
- 학습에 쓰는 법: RL 에서 샘플러와 학습기 로그확률을 비트 일치시켜 중요도 가중치 없이 on-policy 유지; 회귀 테스트 재현성.
- 함정: RMSNorm 은 작은 배치용 split reduction 을 쓰면 깨짐
- 함정: 어텐션은 KV 캐시·페이지 테이블을 커널 전에 갱신해야

```
_batch_invariant_LIB = torch.library.Library("aten", "IMPL")
_batch_invariant_LIB.impl("aten::mm", mm_batch_invariant, dispatch_key)
for tile_id in tl.range(start_pid, num_tiles, NUM_SMS, flatten=True):
```

