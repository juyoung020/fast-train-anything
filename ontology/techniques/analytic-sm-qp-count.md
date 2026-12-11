# 통신 커널이 쓸 SM 수·QP 수를 토폴로지와 통신량으로 해석적으로 계산(자동 튜닝 제거) (`analytic-sm-qp-count`)

- 분류: `autotuning`
- 병목: `compute-bound`, `developer-time`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [deepseek-ai/DeepEP](../../analyses/deepseek-ai__DeepEP.md)

- 근거: [csrc/buffers/ep.hpp · num_sms / num_qps / get_theoretical_num_sms](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/csrc/buffers/ep.hpp), [README.md · Analytical SM & QP count calculation — no more auto-tuning needed](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/README.md)
- 학습에 쓰는 법: 통신·계산 겹치기에서 통신 커널 SM 몫을 모델로 정해 계산 커널 점유를 보장한다
- 함정: 통신이 SM 을 쓰는 만큼 계산(전문가 GEMM)에 쓸 SM 이 줄어듦 — README 는 EP dispatch/combine 이 SM 을 필요로 한다고 명시

