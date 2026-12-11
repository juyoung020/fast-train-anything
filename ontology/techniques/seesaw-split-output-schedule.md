# 출력 행렬이 한 워프그룹 레지스터에 안 들어가면 좌우로 나눠 두 워프그룹이 KV 블록 2개를 교차 갱신(시소 스케줄) (`seesaw-split-output-schedule`)

- 분류: `async-pipelining`
- 병목: `register-pressure`, `tensor-core-underuse`
- 사용 저장소: 1개

## 사례

### [deepseek-ai/FlashMLA](../../analyses/deepseek-ai__FlashMLA.md)

- 근거: [docs/20250422-new-kernel-deep-dive.md · High-Level Design of the New Kernel (seesaw scheduling)](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/docs/20250422-new-kernel-deep-dive.md)
- 효과: claim: 580 → 660 TFlops (5~15% 개선, 계산형); source: README.md; conditions: H800 SXM5
- 학습에 쓰는 법: 누산기가 너무 커 핑퐁(두 출력)을 못 쓸 때 출력 하나를 워프그룹끼리 나누고 스케일 보정 순서를 맞춰 CUDA 코어·텐서코어를 겹친다
- 함정: 메모리형 설정에선 이전 핑퐁 버퍼판보다 약 2% 느림(문서)

```
5. [0] o_L <- o_L*scale_0 + p_0 V_0L
8. [1] o_R <- o_R*(scale_0*scale_1) + p_1 V_1R
9. [0] p_0 <- p_0*scale_1
10.[1] o_R <- o_R + p_0 V_0R
11.[0] o_L <- o_L*scale_1 + p_1 V_1L     # 온라인 softmax 와 수학적으로 동치
```

