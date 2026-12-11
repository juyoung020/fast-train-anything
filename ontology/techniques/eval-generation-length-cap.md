# 평가 생성 길이를 max_length·max_new_tokens 중 작은 값으로 제한 (`eval-generation-length-cap`)

- 분류: `postprocessing-reduction`
- 병목: `postprocessing-cost`, `tail-latency`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [huggingface/peft](../../analyses/huggingface__peft.md)

- 근거: [method_comparison/MetaMathQA/README.md · Runtime performance (get_generation_config)](https://github.com/huggingface/peft/blob/4461435226634ddd12b788d5a28cad6cb0f9c412/method_comparison/MetaMathQA/README.md)
- 효과: claim: 몇 개의 매우 긴 생성이 검증 시간을 3배 이상 늘림, 제한해도 정확도 손실 없음; source: method_comparison/MetaMathQA/README.md; conditions: MetaMathQA
- 학습에 쓰는 법: 평가 루프의 꼬리 지연(소수의 긴 생성)을 잘라 학습 반복 속도를 지킨다

