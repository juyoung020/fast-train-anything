# 소수 헤드의 FP8 인덱서가 q·k 를 ReLU 후 헤드 가중합해 점수, 쿼리마다 top-k(2048) 키만 메인 어텐션에 남김 (`dsa-lightning-indexer-topk`)

- 분류: `attention-kernels`
- 병목: `algorithmic-complexity`, `memory-bandwidth`
- 사용 저장소: 1개

다른 이름: 소수 헤드의 FP8 인덱서가 q·k 를 ReLU 후 헤드 가중합해 점수, 쿼리마다 top-k(2048) 키만 메인 어텐션에 남김 — 코어 어텐션 O(L²)→O(Lk)

## 사례

### [deepseek-ai/DeepSeek-V3.2-Exp](../../analyses/deepseek-ai__DeepSeek-V3.2-Exp.md)

- 근거: [inference/model.py · Indexer.forward (index_topk=2048)](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/87e509a2e5a100d221c97df52c6e8be7835f0057/inference/model.py), [inference/kernel.py · fp8_index_kernel](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/87e509a2e5a100d221c97df52c6e8be7835f0057/inference/kernel.py)
- 효과: claim: V3.1-Terminus 와 벤치 동등(MMLU-Pro 85.0 vs 85.0); source: README.md; conditions: 같은 학습 설정
- 학습에 쓰는 법: 긴 문맥 학습·롤아웃에서 어텐션을 선택적 희소로. 밀집 워밍업으로 인덱서만 먼저 맞추고(KL) 희소 학습.
- 함정: 인덱서 자체는 여전히 O(L²) — FP8·소수 헤드로 싸게 만든 것.
- 함정: top-k 커널이 느리면 이득이 사라짐(DeepSelect 참조).

```
T.gemm(k_smem, q_smem, logits, transpose_A=False, transpose_B=True, clear_accum=True)
for i_h, i3_n in T.Parallel(h, blk_n2):
    logits[i3_n, i_h] = T.max(logits[i3_n, i_h], 0) * q_s_frag[i_h]
T.reduce_sum(logits, logits_sum, dim=1)
```

