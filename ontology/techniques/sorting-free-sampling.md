# Top-K/Top-P 샘플링을 정렬 없이 — 균등 난수 역CDF 샘플 후 두 피벗 이분으로 거부·재시도(블록 스캔·리덕션) (`sorting-free-sampling`)

- 분류: `postprocessing-reduction`
- 병목: `algorithmic-complexity`, `host-sync`, `postprocessing-cost`
- 사용 저장소: 1개

## 사례

### [flashinfer-ai/flashinfer](../../analyses/flashinfer-ai__flashinfer.md)

- 근거: [include/flashinfer/sampling.cuh · TopPSamplingFromProbKernel (low, high, pivot_0, pivot_1)](https://github.com/flashinfer-ai/flashinfer/blob/a27e4bdf46a97cbcb71cadc738245ab9041f8166/include/flashinfer/sampling.cuh)
- 학습에 쓰는 법: RL 정책의 대규모 이산 행동 샘플링을 정렬·호스트 왕복 없이 GPU 에서
- 함정: 피벗 계산은 FTZ 없는 IEEE 연산으로(#769/#774) — 비결정·무한루프 방지
- 함정: probs *= inv_temp 는 저온에서 확률이 1 을 넘을 수 있음(PR #5088 주석)
- 함정: 결정적 스캔은 cub::BlockScan 보다 느림(주석)

```
float low = 0, high = 1.f;
float pivot_0 = probs[row_idx * d + sampled_id];
float pivot_1 = ieee_mul(ieee_add(pivot_0, high), 0.5f);
probs_gt_pivot_0[j] = {(probs_vec[j] > pivot_0) ? probs_vec[j] : 0, ...};
```

