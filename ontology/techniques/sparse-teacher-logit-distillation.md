# 증류 시 토큰당 교사 로짓 256개만 교사 확률로 샘플 (`sparse-teacher-logit-distillation`)

- 분류: `training-loop`
- 병목: `communication`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [ref/google](../../analyses/ref__google.md)

- 근거: [https://arxiv.org/abs/2503.19786 · Section 2.2 Distillation](https://github.com/ref/google/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2503.19786)
- 학습에 쓰는 법: 어휘가 큰 모델 증류 저장·전송 비용 절감

