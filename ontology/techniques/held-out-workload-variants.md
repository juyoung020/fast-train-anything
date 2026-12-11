# 제출 후 무작위로 뽑는 숨은 워크로드 변형(구조·정규화 변경)으로 기준 과적합 튜닝 방지 (`held-out-workload-variants`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 1개

## 사례

### [mlcommons/algorithmic-efficiency](../../analyses/mlcommons__algorithmic-efficiency.md)

- 근거: [scoring/algoperf_v05/generate_held_out_workloads.py · main](https://github.com/mlcommons/algorithmic-efficiency/blob/58491177c1a0cfcf75f6b2331c512a7d6facd842/scoring/algoperf_v05/generate_held_out_workloads.py), [scoring/performance_profile.py · variant_criteria_filter](https://github.com/mlcommons/algorithmic-efficiency/blob/58491177c1a0cfcf75f6b2331c512a7d6facd842/scoring/performance_profile.py)
- 학습에 쓰는 법: 학습 가속 기법을 한 환경에만 맞추지 않았는지 숨긴 변형 환경으로 확인.

