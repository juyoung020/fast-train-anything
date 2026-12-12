# 롤아웃에서 안 쓰는 계산 제거 + 계약 테스트 (`hotloop-dead-compute-removal`)

- 분류: `training-loop`
- 병목: `correctness-risk`
- 사용 저장소: 1개

다른 이름: 핫 루프에서 쓰이지 않는 계산을 지우고 결과가 바뀌지 않는지 계약 테스트

## 사례

### [gyuLee21/2026_AI_Pilot_Challenge-1st_Solution](../../analyses/gyuLee21__2026_AI_Pilot_Challenge-1st_Solution.md)

- 근거: [cuda_fdm/tests/hotloop_val.py · hotloop contract](https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/cuda_fdm/tests/hotloop_val.py)
- 학습에 쓰는 법: 속도 정리 후에도 관측·보상이 같은지 고정 테스트로 지킨다.

