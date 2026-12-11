# 활성 이상치를 채널 스케일로 가중치에 옮기는 동등 변환(앞 LayerNorm 에 접어 넣어 실행 비용 0) (`smoothquant-outlier-migration`)

- 분류: `quantization`
- 병목: `compute-bound`, `numerical-drift`
- 사용 저장소: 2개

다른 이름: SmoothQuant 수정자(정규화→Linear 매핑 자동 추론, 동적 매핑) / 활성 이상치를 채널 스케일로 가중치에 옮기는 동등 변환(앞 LayerNorm 에 접어 넣어 실행 비용 0)

## 사례

### [mit-han-lab/smoothquant](../../analyses/mit-han-lab__smoothquant.md)

- 근거: [smoothquant/smooth.py · smooth_ln_fcs](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/smooth.py)
- 효과: claim: 최대 1.56배 가속·메모리 2배 절감; source: README.md; conditions: FasterTransformer 통합, OPT 계열
- 학습에 쓰는 법: 정책·가치망 INT8 추론 전에 보정 롤아웃으로 채널별 max|X| 를 모아 앞 정규화층에 접어 넣는다
- 함정: 같은 LN 을 공유하는 q/k/v 는 가중치 스케일의 최대를 함께 써야 함(fcs 리스트)
- 함정: α 는 모델마다 다름(README 표에 모델별 α 기재), 이상치가 심할수록 크게
- 함정: LN 뒤에 오지 않는 Linear(o_proj, down_proj)는 이 방법으로 접을 곳이 없음

```
weight_scales = torch.cat([fc.weight.abs().max(dim=0, keepdim=True)[0] for fc in fcs], dim=0)
weight_scales = weight_scales.max(dim=0)[0].clamp(min=1e-5)
scales = (act_scales.pow(alpha) / weight_scales.pow(1 - alpha)).clamp(min=1e-5)
ln.weight.div_(scales); ln.bias.div_(scales)
for fc in fcs: fc.weight.mul_(scales.view(1, -1))
```

### [vllm-project/llm-compressor](../../analyses/vllm-project__llm-compressor.md)

- 근거: [src/llmcompressor/modifiers/transform/smoothquant/base.py · SmoothQuantModifier](https://github.com/vllm-project/llm-compressor/blob/3c8eed95b637159aa93d716eb859b8fb763c95b2/src/llmcompressor/modifiers/transform/smoothquant/base.py)
- 학습에 쓰는 법: SmoothQuant 원본과 같은 식을 모델 구조 자동 매핑으로

