# 목표 정확도는 n=200 실행 평균으로 주장, 코드 전체를 로그와 함께 저장 (`n-trial-mean-accuracy-benchmark`)

- 분류: `measurement`
- 병목: `measurement-error`
- 사용 저장소: 1개

## 사례

### [KellerJordan/cifar10-airbench](../../analyses/KellerJordan__cifar10-airbench.md)

- 근거: [airbench94_muon.py · __main__ (torch.save(dict(code=code, accs=accs)))](https://github.com/KellerJordan/cifar10-airbench/blob/4c1b6d1e3889b037efadcfd5c0ea65b246592362/airbench94_muon.py)
- 학습에 쓰는 법: 속도 레시피 비교 시 '같은 평균 목표 도달 시간'으로 판정(RL 은 시드 여러 개).
- 함정: 단일 실행 정확도는 분산이 커서 0.1%p 비교 불가 — 평균·표준편차로

