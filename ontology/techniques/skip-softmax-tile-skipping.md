# 플래시 어텐션 커널 안에서 KV 타일 최대 점수가 누적 행 최대보다 log2 임계값만큼 작으면 softmax·V 로드·BMM2 를 통째로 생략 (`skip-softmax-tile-skipping`)

- 분류: `sparsity`
- 병목: `compute-bound`, `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [NVIDIA/Model-Optimizer](../../analyses/NVIDIA__Model-Optimizer.md)

- 근거: [modelopt/torch/kernels/sparsity/attention/skip_softmax_helpers.py · _skip_softmax_decision](https://github.com/NVIDIA/Model-Optimizer/blob/2d4efa1e8a8bbc726079cf5e650813f930b66181/modelopt/torch/kernels/sparsity/attention/skip_softmax_helpers.py), [modelopt/torch/sparsity/attention_sparsity/methods/triton_skip_softmax.py · TritonSkipSoftmaxMethod](https://github.com/NVIDIA/Model-Optimizer/blob/2d4efa1e8a8bbc726079cf5e650813f930b66181/modelopt/torch/sparsity/attention_sparsity/methods/triton_skip_softmax.py)
- 학습에 쓰는 법: 긴 문맥 정책/월드모델 추론에서 기여가 무시할 만한 KV 타일을 재학습 없이 건너뛰어 메모리 대역과 연산을 함께 줄임
- 함정: 임계값을 커널의 스케일된 log2 점수 공간으로 바꿔야 함(sm_scale·log2e 곱)
- 함정: 시퀀스 밖 패딩 행은 생략 가능으로 강제해야 유효 행만으로 결정됨
- 함정: 희소율 측정 모드는 atomic_add 카운터를 써서 느림 — 보정 때만 켬

```
can_skip = (tile_row_max < (row_max + skip_threshold_log2)) | (q_pos >= seq_len_q)
# Per-tile: skip entire tile only if ALL valid rows are negligible
skip_tile = tl.min(can_skip.to(tl.int32)) == 1
```

