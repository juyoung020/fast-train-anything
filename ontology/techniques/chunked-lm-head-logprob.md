# 은닉→어휘 투영을 어휘 타일별로 하며 온라인 logsumexp 통계만 누적(전체 로짓 미생성) (`chunked-lm-head-logprob`)

- 분류: `kernel-fusion`
- 병목: `activation-memory`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [huggingface/trl](../../analyses/huggingface__trl.md)

- 근거: [trl/kernels/chunked_logprob.py · _forward_kernel](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/trl/kernels/chunked_logprob.py), [trl/kernels/chunked_logprob.py · _addmm_fp32](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/trl/kernels/chunked_logprob.py)
- 학습에 쓰는 법: GRPO 로그확률·엔트로피를 [토큰, 어휘] 로짓 없이 계산해 큰 어휘 모델의 피크 메모리를 줄인다
- 함정: 어휘 청크 곱을 bf16 으로 반올림한 뒤 합치면 엔트로피가 수십 스텝에 걸쳐 낮아지는 편향 → addmm out_dtype=float32
- 함정: 엔트로피·top1 등 부가 출력은 constexpr 플래그로 요청 시만 계산

```
# One program per token: fold one vocabulary chunk of its logits into the running online-logsumexp statistics
new_m = tl.maximum(m, tl.max(z, axis=0))
rescale = tl.exp(m - new_m)
e = tl.where(mask, tl.exp(z - new_m), 0.0)
s = s * rescale + tl.sum(e, axis=0)
```

