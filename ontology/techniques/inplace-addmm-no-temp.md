# 블록 오차 전파 W -= E·H 를 torch.addmm(out=W, alpha=-1) 로 — 곱 결과 임시 버퍼(쓰기+읽기) 제거, 행 타일링도 불필요 (`inplace-addmm-no-temp`)

- 분류: `memory-layout`
- 병목: `memory-capacity`, `memory-roundtrip`
- 사용 저장소: 1개

## 사례

### [ModelCloud/GPTQModel](../../analyses/ModelCloud__GPTQModel.md)

- 근거: [gptqmodel/quantization/gptq.py · _propagate_block_error](https://github.com/ModelCloud/GPTQModel/blob/1165802e35751d3914929233385057207e74079a/gptqmodel/quantization/gptq.py)
- 효과: claim: MPS 에서 1.5배; source: gptqmodel/quantization/gptq.py; conditions: 4096 폭 층, 주석
- 학습에 쓰는 법: 갱신식 A -= B·C 는 out= 누적 GEMM 으로 써서 큰 임시 텐서를 만들지 않는다

```
# ``addmm`` with ``out=`` accumulates straight into the trailing weight, so
# the product never becomes a second full-size buffer. On MPS that is also
# 1.5x faster than materializing it and subtracting
torch.addmm(trailing_weight, block_error, trailing_factor, alpha=-1.0, beta=1.0, out=trailing_weight)
```

