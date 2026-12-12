# 잔차 더하기+편향+LayerNorm 을 한 커널로 (`fused-residual-layernorm-single-pass`)

- 분류: `kernel-fusion`
- 병목: `launch-overhead`, `memory-bandwidth`, `memory-roundtrip`
- 사용 저장소: 1개

다른 이름: 잔차 더하기+편향+LayerNorm 을 한 커널로, 스레드당 VPT 원소를 벡터 복사로 레지스터에 올리고 (합, 제곱합) 쌍을 BlockReduce 한 번으로 평균·분산 계산

## 사례

### [NVIDIA/TensorRT](../../analyses/NVIDIA__TensorRT.md)

- 근거: [plugin/skipLayerNormPlugin/skipLayerNormKernel.cu · skipln_vec / skiplnDQQ](https://github.com/NVIDIA/TensorRT/blob/249202464db09fcc17661af1c51a7f9c282e94cd/plugin/skipLayerNormPlugin/skipLayerNormKernel.cu)
- 학습에 쓰는 법: 정책망 잔차 블록의 Add+LayerNorm 을 한 커널로 — 직접 짤 때 (합, 제곱합) 한 번 축소로 동기화 1회
- 함정: E[x²]-E[x]² 단일 통과는 fp16 에서 상쇄 오차 위험 — 1/ld 를 먼저 곱해 범위를 줄임
- 함정: 행 길이 = TPB×VPT 로 고정(컴파일 상수) — 다른 은닉 크기는 별도 인스턴스
- 함정: int8 판은 half2 로 합산(skiplnDQQ) — 정밀도 손실 감수

```
copy<sizeof(T) * VPT>(&input[idx], inLocal);
copy<sizeof(T) * VPT>(&skip[idx], skipLocal);
for (int32_t it = 0; it < VPT; it++) {
    inLocal[it] += skipLocal[it]; if (hasBias) inLocal[it] += biasLocal[it];
    const T tmp = rld * inLocal[it]; local += tmp; local2 += tmp * inLocal[it]; }
auto const sumKV = BlockReduce(tempStorage).Reduce(kvp<T>(local, local2), ...);
rsigma = rsqrt(sumKV.value - mu * mu + epsilon);
```

