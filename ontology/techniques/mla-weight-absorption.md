# MLA 추론에서 wkv_b 를 쿼리 쪽(q_nope)과 출력 쪽에 흡수해 KV 캐시는 압축 잠재 (`mla-weight-absorption`)

- 분류: `kv-cache`
- 병목: `kv-cache-memory`, `memory-bandwidth`
- 사용 저장소: 1개

다른 이름: MLA 추론에서 wkv_b 를 쿼리 쪽(q_nope)과 출력 쪽에 흡수해 KV 캐시는 압축 잠재(kv_lora_rank)+RoPE 부분만 저장하고 어텐션을 잠재 공간에서 계산

## 사례

### [deepseek-ai/DeepSeek-V3](../../analyses/deepseek-ai__DeepSeek-V3.md)

- 근거: [inference/model.py · MLA.forward (attn_impl == 'absorb')](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py)
- 효과: claim: KV 캐시 토큰당 70.272 KB (Qwen-2.5 72B 의 1/4.66); source: https://arxiv.org/abs/2505.09343; conditions: BF16
- 학습에 쓰는 법: 추론(롤아웃) 메모리 대역이 병목일 때 저랭크 KV 를 캐시하고 업프로젝션을 쿼리에 흡수.
- 함정: 디코드엔 이득, 긴 프리필엔 naive 가 FLOP 이 적을 수 있다.

```
q_nope = torch.einsum("bshd,hdc->bshc", q_nope, wkv_b[:, :self.qk_nope_head_dim])
scores = (torch.einsum("bshc,btc->bsht", q_nope, self.kv_cache[:bsz, :end_pos]) +
          torch.einsum("bshr,btr->bsht", q_pe, self.pe_cache[:bsz, :end_pos])) * self.softmax_scale
```

