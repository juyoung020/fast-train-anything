# estimate_mfu — PaLM 식 6N + 12LHQT FLOPs/토큰, A100 bf16 312 TFLOPS 대비 (`mfu-accounting`)

- 분류: `measurement`
- 병목: `measurement-error`
- 사용 저장소: 4개

다른 이름: GPU 모델별 이론 FLOPS 표로 MFU 를 매 스텝 출력 / MFU = tokens/s × (6N + 12·L·H·S) / 이론 FLOPS / PaLM 정의 MFU(관측 처리량/이론 최대)로 TPU v4 GPT 구성 벤치 / estimate_mfu — PaLM 식 6N + 12LHQT FLOPs/토큰, A100 bf16 312 TFLOPS 대비

## 사례

### [google/paxml](../../analyses/google__paxml.md)

- 근거: [README.md · Benchmark on Cloud TPU v4](https://github.com/google/paxml/blob/29db6850c30b57c92a0bc9d324ee7f73f9e63add/README.md)
- 학습에 쓰는 법: 튜닝 효과를 MFU 로 비교

### [huggingface/picotron](../../analyses/huggingface__picotron.md)

- 근거: [picotron/utils.py · get_mfu](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/utils.py)
- 학습에 쓰는 법: 트랜스포머 학습 속도 보고의 표준 공식(어텐션 항 포함).
- 함정: 이론 FLOPS가 989.5T(H100 dense BF16) 하드코딩.

```
flops_per_token = 6 * num_params + 12 * num_layers * hidden_dim * seq_len
mfu = tokens_per_second * flops_per_token / theoretical_flops * 100
```

### [karpathy/llm.c](../../analyses/karpathy__llm.c.md)

- 근거: [llmc/mfu.h · get_flops_promised](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/mfu.h)
- 학습에 쓰는 법: 속도 개선은 tokens/s 와 MFU 둘 다로 보고해야 상한 대비 위치를 안다.
- 함정: 코어 수·클럭으로 보정하지만 실제 부스트 클럭과 다를 수 있다.

### [karpathy/nanoGPT](../../analyses/karpathy__nanoGPT.md)

- 근거: [model.py · estimate_mfu](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py)
- 학습에 쓰는 법: 로그에 MFU를 같이.

