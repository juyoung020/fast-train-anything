# K/V 를 저랭크 잠재 벡터로 압축해 캐시하고 RoPE 는 분리된 작은 차원으로(Multi-head Latent Attention) (`mla-latent-kv-compression`)

- 분류: `kv-cache`
- 병목: `kv-cache-memory`, `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [deepseek-ai/DeepSeek-V2](../../analyses/deepseek-ai__DeepSeek-V2.md)

- 근거: [README.md · MLA](https://github.com/deepseek-ai/DeepSeek-V2/blob/ec98ee3cbffc32104cd55dba8af884b3d772602a/README.md), [https://arxiv.org/abs/2405.04434 · Multi-head Latent Attention](https://github.com/deepseek-ai/DeepSeek-V2/blob/ec98ee3cbffc32104cd55dba8af884b3d772602a/https://arxiv.org/abs/2405.04434)
- 효과: claim: KV 캐시 93.3% 감소, 처리량 5.76배; source: README.md; conditions: 67B 대비
- 학습에 쓰는 법: 긴 롤아웃 생성 시 KV 메모리를 줄여 배치를 키운다.

