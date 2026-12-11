# 결정적 추론(SGLang)+Megatron 결정 모드+NCCL Ring·cuBLAS 작업공간 고정으로 RL 실험 비트 재현 (`bitwise-deterministic-rl`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 1개

## 사례

### [THUDM/slime](../../analyses/THUDM__slime.md)

- 근거: [docs/en/advanced/reproducibility.md · deterministic training](https://github.com/THUDM/slime/blob/8ec3d9edd9d19ac08e989770dad502f9e3d4db89/docs/en/advanced/reproducibility.md)
- 학습에 쓰는 법: 최적화 전후 학습 곡선을 비트 단위로 비교해 결과 변경 여부를 판정한다
- 함정: FlashAttention 3 제거 필요

```
--sglang-enable-deterministic-inference
--sglang-attention-backend flashinfer
--deterministic-mode
"NCCL_ALGO": "Ring", "NVTE_ALLOW_NONDETERMINISTIC_ALGO": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"
```

