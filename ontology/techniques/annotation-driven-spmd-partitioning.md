# GSPMD: 소수 텐서 샤딩 주석으로 컴파일러가 모든 연산 분할 추론 (`annotation-driven-spmd-partitioning`)

- 분류: `multi-device`
- 병목: `communication`, `developer-time`
- 사용 저장소: 1개

## 사례

### [ref/google](../../analyses/ref__google.md)

- 근거: [https://arxiv.org/abs/2105.04663 · abstract](https://github.com/ref/google/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2105.04663)
- 효과: claim: 50% to 62% compute utilization on up to 2048 TPUv3 cores, up to 1T params; source: https://arxiv.org/abs/2105.04663; conditions: 논문
- 학습에 쓰는 법: 단일 장치 코드에 주석만 달아 확장

