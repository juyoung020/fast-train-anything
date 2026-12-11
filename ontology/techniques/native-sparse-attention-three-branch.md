# 압축(l=32,d=16)·선택(블록 64, 16개)·슬라이딩 창(512) 세 갈래 희소 어텐션을 처음부터 학습, GQA 그룹 단위로 선택 블록을 SRAM 에 올리는 Triton 커널 (`native-sparse-attention-three-branch`)

- 분류: `attention-kernels`
- 병목: `algorithmic-complexity`, `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [ref/deepseek](../../analyses/ref__deepseek.md)

- 근거: [https://arxiv.org/abs/2502.11089 · NSA 3.4 Kernel Design](https://github.com/ref/deepseek/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2502.11089)
- 효과: claim: 64k 에서 forward 9.0배, backward 6.0배(FlashAttention-2 대비), 디코드 기대 11.6배; source: https://arxiv.org/abs/2502.11089; conditions: 디코드는 메모리 접근량 기반 추정
- 학습에 쓰는 법: 긴 문맥 학습 비용을 학습 가능한 희소 구조로.

