# 한 번만 읽는 가중치는 L2 evict_first 캐시 힌트로 읽어 재사용 데이터(활성·출력) 자리를 지킴 (`l2-evict-first-streaming-loads`)

- 분류: `memory-layout`
- 병목: `cache-miss`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [IST-DASLab/marlin](../../analyses/IST-DASLab__marlin.md)

- 근거: [marlin/marlin_cuda_kernel.cu · cp_async4_stream](https://github.com/IST-DASLab/marlin/blob/1f25790bdd49fba53106164a24666dade68d7c90/marlin/marlin_cuda_kernel.cu)
- 학습에 쓰는 법: 큰 가중치 스트리밍 + 작은 활성 재사용 구조(배치 작은 추론·롤아웃)에서 L2를 활성용으로 남긴다
- 함정: sm80 이상 PTX 필요

```
"   createpolicy.fractional.L2::evict_first.b64 p, 1.0;"
"   cp.async.cg.shared.global.L2::cache_hint [%0], [%1], %2, p;\n"
```

