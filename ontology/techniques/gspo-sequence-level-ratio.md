# 중요도 비율을 길이 정규화 시퀀스 확률비로, 클립도 시퀀스 단위(범위 3e-4/4e-4) (`gspo-sequence-level-ratio`)

- 분류: `optimizer-design`
- 병목: `numerical-drift`, `sample-efficiency`
- 사용 저장소: 1개

## 사례

### [ref/alibaba](../../analyses/ref__alibaba.md)

- 근거: [https://arxiv.org/abs/2507.18071 · GSPO](https://github.com/ref/alibaba/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2507.18071)
- 효과: claim: MoE RL 에서 Routing Replay 불필요(업데이트당 활성 전문가 약 10% 변동), 추론 엔진 확률 그대로 사용 가능; source: https://arxiv.org/abs/2507.18071; conditions: Qwen3-30B-A3B
- 학습에 쓰는 법: 학습 엔진 로그확률 재계산을 생략해 RL 반복 시간을 줄인다.
- 함정: 클립 범위가 GRPO(0.2/0.27)와 단위가 전혀 다름

```
s_i = (pi_theta(y_i|x) / pi_old(y_i|x))^(1/|y_i|) = exp(mean token log-ratio)
```

