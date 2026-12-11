# 층별 단독 압축 시 종단 PSNR을 측정해 임계값을 넘는 가장 낮은 비트를 고르는 혼합 비트 레시피 (`sensitivity-mixed-bit-recipe`)

- 분류: `quantization`
- 병목: `correctness-risk`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [apple-aiml-research/ml-stable-diffusion](../../analyses/apple-aiml-research__ml-stable-diffusion.md)

- 근거: [python_coreml_stable_diffusion/mixed_bit_compression_pre_analysis.py · build_recipe / benchmark_signal_integrity / descending_psnr_order](https://github.com/apple-aiml-research/ml-stable-diffusion/blob/ea2805dc1945be20561c77e5f6d1d9a5a637cda2/python_coreml_stable_diffusion/mixed_bit_compression_pre_analysis.py)
- 효과: claim: SDXL Unet 4.04비트 혼합 팔레트; source: README.md; conditions: 공개 레시피 기준
- 학습에 쓰는 법: 정책·가치망 양자화 비트를 층별 민감도(같은 입력에서 행동·가치 차이)로 자동 결정
- 함정: 층 단독 영향 합이 누적 영향과 다를 수 있음 — 누적 곡선(cumulative)으로 재확인
- 함정: 같은 시드·프롬프트로 PSNR을 재야 비교 가능

```
NBITS = [1, 2, 4, 6, 8]
for nbits in NBITS:
    avg_psnr = sum(results[str(nbits)][key])/len(RANDOM_TEST_DATA)
    if avg_psnr > psnr_threshold:
        achieved_nbits = nbits
        break
```

