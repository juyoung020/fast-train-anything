# 초안 토큰을 목표 모델 한 번으로 검증하고 확률비 u<p/q 로 수락, 거절 시 잔여 분포에서 재표본 (`speculative-rejection-sampling`)

- 분류: `speculative-decoding`
- 병목: `latency-bound`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [vllm-project/vllm](../../analyses/vllm-project__vllm.md)

- 근거: [vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py · _rejection_kernel](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py)
- 학습에 쓰는 법: 롤아웃 생성 지연이 학습 병목이면 작은 초안 모델로 여러 토큰을 미리 뽑고 정책으로 한 번에 검증한다(분포 보존)
- 함정: 탐욕(greedy) 모드는 argmax 일치로, 표본 모드는 확률비로 판정해야 출력 분포가 목표 모델과 같다

```
u = tl_rand32(step_seed, pos, includes_zero=False)
...
accepted = u < rate
...
accepted = target_argmax == draft_sampled
```

