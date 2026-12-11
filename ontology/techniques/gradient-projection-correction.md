# 추론 후 제약 위반 에너지의 기울기로 몇 스텝 투영 보정 (`gradient-projection-correction`)

- 분류: `convergence-control`
- 병목: `correctness-risk`
- 사용 저장소: 1개

## 사례

### [pnnl/neuromancer](../../analyses/pnnl__neuromancer.md)

- 근거: [src/neuromancer/modules/solvers.py · GradientProjection](https://github.com/pnnl/neuromancer/blob/3f71d76088711e181624d01d3063af38c5565260/src/neuromancer/modules/solvers.py)
- 학습에 쓰는 법: 정책 출력의 제약 위반을 저비용 몇 스텝 보정으로 줄인다(후처리 안전 필터).
- 함정: num_steps·step_size 고정 - 수렴 보장 없음

