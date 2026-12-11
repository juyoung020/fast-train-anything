# LAMB 로 배치 4배 키워 같은 PP 에서 파이프라인 거품 87.5% 감소 (`lamb-large-batch-fewer-bubbles`)

- 분류: `optimizer-design`
- 병목: `gpu-idle`
- 사용 저장소: 1개

## 사례

### [ref/bytedance](../../analyses/ref__bytedance.md)

- 근거: [https://arxiv.org/abs/2402.15627 · LAMB](https://github.com/ref/bytedance/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2402.15627)
- 효과: claim: 거품 87.5% 감소; source: https://arxiv.org/abs/2402.15627; conditions: 175B
- 학습에 쓰는 법: PP 거품이 큰 설정에서 배치 확장.
- 함정: 본문은 4배, 절제 실험은 3배로 표기가 다름

