# 기울기 reduce를 BF16으로, 파라미터 gather를 FP8로 해 DP 통신량 절감(DP≥128 링 알고리즘은 수치 주의, SHARP는 안전) (`bf16-grad-reduce`)

- 분류: `communication-overlap`
- 병목: `communication`, `network-bandwidth`
- 사용 저장소: 1개

## 사례

### [NVIDIA-NeMo/Megatron-Bridge](../../analyses/NVIDIA-NeMo__Megatron-Bridge.md)

- 근거: [docs/performance-guide.md · Communication Data Types / Performance at Scale](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/2e5d458814049b7b4d9bbd20ec1ce5955d70dda8/docs/performance-guide.md)
- 학습에 쓰는 법: 대역폭 바운드 DP 통신은 정밀도부터 낮춰 본다.
- 함정: 큰 DP의 링 순차 누적은 BF16 정밀도 문제 가능(문서).

