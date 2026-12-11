# 양자화 스케일을 MMA 조각 소유 단위(워프·스레드)로 잡아 역양자화를 레지스터에서 바로 (`per-warp-quant-granularity`)

- 분류: `quantization`
- 병목: `instruction-throughput`, `numerical-drift`
- 사용 저장소: 1개

## 사례

### [thu-ml/SageAttention](../../analyses/thu-ml__SageAttention.md)

- 근거: [sageattention/core.py · qk_quant_gran="per_warp" / per_thread_int8](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/core.py)
- 학습에 쓰는 법: 블록 스케일 크기를 스레드-데이터 매핑에 맞춰 스케일 로드가 공유메모리 왕복 없이 끝나게
- 함정: 세밀할수록 스케일 저장·로드 비용 증가

