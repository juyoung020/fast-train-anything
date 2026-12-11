# 제약마다 등식 여부 리스트를 솔버에 넘겨 구조 감지 돕기 (`explicit-equality-flags`)

- 분류: `problem-structure`
- 병목: `developer-time`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [jgillis/fatrop_demo](../../analyses/jgillis__fatrop_demo.md)

- 근거: [fatrop_nlpsol.py · options["equality"] = equality](https://github.com/jgillis/fatrop_demo/blob/30a3bbb78bc451bc54b70c2b10a9917cf93afc50/fatrop_nlpsol.py)
- 학습에 쓰는 법: 저수준 NLP 를 직접 조립할 때 등식/부등식 구분을 넘겨 솔버가 동역학 연결 제약을 단계 경계로 인식하게 한다.
- 함정: Opti 인터페이스는 자동 추론하지만 nlpsol 저수준 경로에선 직접 넘겨야 한다

