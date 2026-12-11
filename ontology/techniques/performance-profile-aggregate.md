# 워크로드별 목표 도달 시간을 최고 제출 대비 비율 τ 로 정규화해 누적분포 ρ(τ) 면적으로 순위 (`performance-profile-aggregate`)

- 분류: `measurement`
- 병목: `measurement-error`
- 사용 저장소: 1개

## 사례

### [mlcommons/algorithmic-efficiency](../../analyses/mlcommons__algorithmic-efficiency.md)

- 근거: [scoring/performance_profile.py · compute_performance_profiles](https://github.com/mlcommons/algorithmic-efficiency/blob/58491177c1a0cfcf75f6b2331c512a7d6facd842/scoring/performance_profile.py), [scoring/performance_profile.py · get_workloads_time_to_target](https://github.com/mlcommons/algorithmic-efficiency/blob/58491177c1a0cfcf75f6b2331c512a7d6facd842/scoring/performance_profile.py)
- 학습에 쓰는 법: 여러 환경·과제에서 학습 레시피를 비교할 때 평균 속도비 대신 성능 프로파일로 '얼마나 자주 최고에 가까운가'를 본다.
- 함정: 목표 미도달은 τ=∞ — 한 워크로드라도 실패하면 손해(견고성 반영)

