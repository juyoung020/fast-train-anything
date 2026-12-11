# Q-norm·Q-RoPE·어텐션·O-RoPE(켤레)·FP8 캐스트를 한 커널로 융합해 작은 전·후처리 커널 제거 (`fuse-small-pre-post-ops`)

- 분류: `postprocessing-reduction`
- 병목: `launch-overhead`, `memory-roundtrip`, `postprocessing-cost`, `preprocessing-cost`
- 사용 저장소: 1개

## 사례

### [deepseek-ai/FlashMLA](../../analyses/deepseek-ai__FlashMLA.md)

- 근거: [csrc/api/fused_norm_rope_attn_rope_cast_fwd.cpp · fused-norm-rope-attn-rope-cast](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/api/fused_norm_rope_attn_rope_cast_fwd.cpp), [README.md · Test & benchmark the fused norm RoPE attn RoPE cast kernel](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/README.md)
- 효과: claim: 작은 연산을 많이 융합해도 TFlops 가 같거나 약간 높음, B200 프리필 1460 TFlops; source: README.md; conditions: B200, CUDA 13.3
- 학습에 쓰는 법: 주 연산 앞뒤의 정규화·위치 인코딩·형변환을 주 커널 프롤로그/에필로그로 흡수
- 함정: 융합 커널은 유연성이 떨어짐(README 의 at the cost 문구)

