# 과제 샘플로 전문가 선택 통계(gate/token 점수)를 모아 누적 top_p 전문가만 학습 파라미터로 (`expert-specialized-finetuning`)

- 분류: `memory-saving`
- 병목: `memory-capacity`, `optimizer-state-memory`
- 사용 저장소: 1개

다른 이름: 과제 샘플로 전문가 선택 통계(gate/token 점수)를 모아 누적 top_p 전문가만 학습 파라미터로, 나머지는 register_buffer 로 바꿔 기울기·옵티마이저 상태 자체를 없앤다

## 사례

### [deepseek-ai/ESFT](../../analyses/deepseek-ai__ESFT.md)

- 근거: [esft.py · to_buffer / to_param / to_esft](https://github.com/deepseek-ai/ESFT/blob/3746ca74410c92163cc521571dbd17579bfdc962/esft.py), [scripts/expert/generate_expert_config.py · get_summary](https://github.com/deepseek-ai/ESFT/blob/3746ca74410c92163cc521571dbd17579bfdc962/scripts/expert/generate_expert_config.py)
- 학습에 쓰는 법: 큰 MoE 정책·모델 미세조정 시 관련 전문가만 학습 — requires_grad=False 보다 확실히 옵티마이저 상태가 생기지 않게 버퍼로 바꾼다.
- 함정: DDP 에 학습 파라미터가 없으면 오류 — dummy 파라미터 추가.
- 함정: EP 에서 모든 랭크가 같은 횟수 all2all 역전파를 하도록 최하위 학습 층 입력에 requires_grad_ 강제(train_ep.py).

```
for expert_id in range(len(layer.mlp.experts)):
    if expert_id in trainable_experts:
        to_param(layer.mlp.experts[expert_id])
    else:
        to_buffer(layer.mlp.experts[expert_id])
```

