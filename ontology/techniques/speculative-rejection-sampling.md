# 초안 토큰을 목표 모델 한 번으로 검증하고 확률비 u<p/q 로 수락, 거절 시 잔여 분포에서 재표본 (`speculative-rejection-sampling`)

- 분류: `speculative-decoding`
- 병목: `latency-bound`, `memory-bandwidth`, `postprocessing-cost`
- 사용 저장소: 2개

다른 이름: 초안 샘플러를 목표 온도·시드로 맞춰 거절 표본(p 대 q 비교) / 초안 토큰을 목표 모델 한 번으로 검증하고 확률비 u<p/q 로 수락, 거절 시 잔여 분포에서 재표본

## 사례

### [ggml-org/llama.cpp](../../analyses/ggml-org__llama.cpp.md)

- 근거: [common/speculative.cpp · draft sampler rebuild (sparams.seed, samplers)](https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/common/speculative.cpp)
- 학습에 쓰는 법: 초안·목표 분포를 같은 온도로 맞춰야 수락 확률식이 맞다
- 함정: 초안·목표 어휘(vocab)·BOS/EOS 가 다르면 투기 디코딩을 끈다(경고)

```
// Rebuild seq_id's draft sampler at the target's temperature: rejection weighs q against p, so
// both have to sample alike. Only temp and seed carry over; the draft keeps its own top_k.
```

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

