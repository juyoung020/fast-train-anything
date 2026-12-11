# Vulkan SPIR-V·드라이버 파이프라인 캐시를 파일로 저장해 콜드 스타트 제거(엄격한 무효화) (`gpu-pipeline-binary-cache`)

- 분류: `jit-compilation`
- 병목: `recompilation`, `tail-latency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [Tencent/ncnn](../../analyses/Tencent__ncnn.md)

- 근거: [docs/developer-guide/vulkan-pipeline-cache.md · PipelineCache](https://github.com/Tencent/ncnn/blob/e5cf8b5fc6eef88c1bd91959ca2d17f5fcc3bc8c/docs/developer-guide/vulkan-pipeline-cache.md)
- 학습에 쓰는 법: 셰이더/커널 런타임 컴파일 비용을 첫 에피소드 지연에서 빼기 위해 바이너리 캐시를 디스크에 둔다
- 함정: 셰이더·플랫폼·GPU·드라이버가 바뀌면 캐시를 엄격히 거부, 로드 실패는 캐시 미스로 처리

```
persistent cache file
  ncnn cache header
  spir-v cache section
  vulkan pipeline cache blob
```

