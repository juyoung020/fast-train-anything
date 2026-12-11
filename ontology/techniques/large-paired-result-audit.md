# 최적화 전후 결과를 17,372쌍(34,744회 호출) 독립 감사로 확인. 수렴 손실 없음, 외부 반복 수 변화 없음, 목적값 최대 차이 0.0 (`large-paired-result-audit`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 1개

## 사례

### [dietmarwo/SQP-craft](../../analyses/dietmarwo__SQP-craft.md)

- 근거: [docs/performance-30/RESULTS.md · Paired independent NLP audit](https://github.com/dietmarwo/SQP-craft/blob/912875425e277750b42ccba992d4561e8d4a0da2/docs/performance-30/RESULTS.md)
- 학습에 쓰는 법: 속도를 바꾼 뒤에는 대량의 짝지은 입력으로 결과 동일성(반복 수 포함)을 감사한다.
- 함정: 직접 QP 경로가 CUTEst 1,036개 문제에서 마지막 비트를 바꿔 검토 표시가 붙었다

