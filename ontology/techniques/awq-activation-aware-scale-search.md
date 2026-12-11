# 입력 채널 스케일 s = (평균 활성 크기)^α 를 α 20단계 격자로 탐색해 양자화 전후 블록 출력 MSE 최소 선택, 스케일은 앞 LayerNorm·선형층에 흡수 (`awq-activation-aware-scale-search`)

- 분류: `quantization`
- 병목: `memory-bandwidth`, `numerical-drift`, `wallclock-eval-cost`
- 사용 저장소: 2개

다른 이름: AWQ — 채널 스케일 s = x_mean^r / w_mean^(1-r) 를 r 격자(기본 20점)로 탐색, 각 후보마다 Q(W·s)/s 로 부모 모듈 출력을 재계산해 FP16 출력과의 MSE 최소 선택 / 입력 채널 스케일 s = (평균 활성 크기)^α 를 α 20단계 격자로 탐색해 양자화 전후 블록 출력 MSE 최소 선택, 스케일은 앞 LayerNorm·선형층에 흡수

## 사례

### [mit-han-lab/llm-awq](../../analyses/mit-han-lab__llm-awq.md)

- 근거: [awq/quantize/auto_scale.py · auto_scale_block._search_module_scale](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/auto_scale.py)
- 학습에 쓰는 법: 정책을 저비트로 배포할 때 롤아웃 관측 분포로 보정한 활성 인지 스케일을 쓴다(역전파 없이 수 분)
- 함정: 스케일을 앞 층(LayerNorm 가중치·이전 fc)에 흡수할 수 있는 구조에서만 추론 비용 0
- 함정: 보정 데이터 분포가 실제와 다르면 스케일이 어긋난다

```
x_max = get_act_scale(x)
n_grid = 20
for ratio in range(n_grid):
    ratio = ratio * 1 / n_grid
    scales = x_max.pow(ratio).clamp(min=1e-4).view(-1)
    scales = scales / (scales.max() * scales.min()).sqrt()
    ...
    loss = (org_out - out).float().pow(2).mean().item()
```

### [vllm-project/llm-compressor](../../analyses/vllm-project__llm-compressor.md)

- 근거: [src/llmcompressor/modifiers/transform/awq/base.py · AWQModifier._compute_best_scale](https://github.com/vllm-project/llm-compressor/blob/3c8eed95b637159aa93d716eb859b8fb763c95b2/src/llmcompressor/modifiers/transform/awq/base.py)
- 학습에 쓰는 법: 저비트 가중치 배포 전, 활성 크기에 비례한 채널 보호 스케일을 실제 출력 오차로 고른다
- 함정: duo_scaling 은 채널별 양자화일 때만, 'both' 는 격자 절반씩
- 함정: GQA 는 k/v 차원에 맞게 스케일 압축·확장 필요(_expand_scales_for_gqa)
- 함정: 후보마다 관측기 통계를 지워야 이전 후보 범위가 섞이지 않음(delete_statistics)

```
if use_duo_scaling:
    scales = (x_mean.pow(ratio) / (w_mean.pow(1 - ratio) + 1e-4)).clamp(min=1e-4)
else:
    scales = x_mean.pow(ratio).clamp(min=1e-4).view(-1)
scales = scales / (scales.max() * scales.min()).sqrt()
... int_w_outputs = self._run_samples(mapping.parent)
loss = self._compute_loss(fp16_outputs, int_w_outputs)
```

