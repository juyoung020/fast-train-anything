# temperature·min-P·범주 표본을 softmax 없이 로짓 한 번 훑기로 (`gumbel-max-fused-sampling`)

- 분류: `postprocessing-reduction`
- 병목: `launch-overhead`, `memory-roundtrip`, `postprocessing-cost`
- 사용 저장소: 1개

다른 이름: temperature·min-P·범주 표본을 softmax 없이 로짓 한 번 훑기로 — argmax(l/T + Gumbel), min-P 는 l >= max + ln(min_p)

## 사례

### [turboderp-org/exllamav3](../../analyses/turboderp-org__exllamav3.md)

- 근거: [exllamav3/exllamav3_ext/generator/sampling_fused.cu · fused sampling kernels (mode 0..3)](https://github.com/turboderp-org/exllamav3/blob/896a4f1213ce48138cc5837a6417d41cf5d4bf33/exllamav3/exllamav3_ext/generator/sampling_fused.cu), [exllamav3/exllamav3_ext/generator/gumbel.cu · gumbel_noise_kernel_f16](https://github.com/turboderp-org/exllamav3/blob/896a4f1213ce48138cc5837a6417d41cf5d4bf33/exllamav3/exllamav3_ext/generator/gumbel.cu)
- 학습에 쓰는 법: RL 롤아웃의 행동 샘플링(이산 행동·토큰)을 softmax·정렬 없이 Gumbel-max 한 커널로 끝내 후처리를 줄인다
- 함정: 동점은 가장 낮은 인덱스를 고르게 해야 블록 분할과 무관하게 같은 토큰(결정성)
- 함정: 노이즈를 (시드, 인덱스) Philox 로 만들면 융합판과 비융합 참조가 같은 토큰을 고른다

```
//   p_i >= min_p * p_max                    <=>  l_i >= M + ln(min_p),  M = max(l)
//   softmax(l)^(1/T) renormalized           <=>  softmax(l / T)
//   categorical sample from softmax(l / T)  ==   argmax(l_i / T + g_i), g_i ~ Gumbel(0, 1)
```

