# KV 를 양자화 기호로 바꾼 뒤 (층, 채널) 별 CDF 로 GPU 산술 부호화해 저장·전송량 축소(CacheGen) (`gpu-entropy-coding-compression`)

- 분류: `data-pipeline`
- 병목: `memory-capacity`, `network-bandwidth`
- 사용 저장소: 1개

## 사례

### [LMCache/LMCache](../../analyses/LMCache__LMCache.md)

- 근거: [csrc/cuda/ac_enc.cu · encode_kernel](https://github.com/LMCache/LMCache/blob/c8aea156c6f03d316825305415a9ca3926c3e740/csrc/cuda/ac_enc.cu)
- 학습에 쓰는 법: 노드 간 큰 텐서(체크포인트·KV)를 보낼 때 대역폭이 병목이면 GPU 에서 엔트로피 부호화로 줄여 보낸다
- 함정: 스레드 하나가 한 (층, 채널) 의 모든 토큰을 순차 부호화 — 병렬성은 층×채널 수에 묶인다
- 함정: 손실 압축(양자화) 이므로 품질 확인 필요

```
// This is assuming each thread will process all the tokens in the same layer and channel
__global__ void encode_kernel(const uint16_t* cdf, const uint8_t* input_sym, uint8_t* output_buffer, ...)
```

