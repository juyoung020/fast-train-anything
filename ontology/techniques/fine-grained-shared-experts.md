# 전문가를 잘게 쪼개 활성 조합 수를 늘리고, 공통 지식은 항상 켜지는 공유 전문가로 분리 (`fine-grained-shared-experts`)

- 분류: `model-reduction`
- 병목: `compute-bound`
- 사용 저장소: 1개

## 사례

### [deepseek-ai/DeepSeek-MoE](../../analyses/deepseek-ai__DeepSeek-MoE.md)

- 근거: [README.md · fine-grained expert segmentation and shared experts isolation](https://github.com/deepseek-ai/DeepSeek-MoE/blob/66edeee5a4f75cbd76e0316229ad101805a90e01/README.md)
- 효과: claim: 약 40% 계산으로 7B 밀집과 동등; source: README.md; conditions: 2T 토큰
- 학습에 쓰는 법: 같은 FLOPs 에 용량을 늘리는 구조 선택.

