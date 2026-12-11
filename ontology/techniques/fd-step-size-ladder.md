# 유한차분 민감도의 스텝 크기를 사다리로 스캔해 선택하고 근거 파일로 저장 (`fd-step-size-ladder`)

- 분류: `verification`
- 병목: `correctness-risk`, `numerical-drift`
- 사용 저장소: 1개

## 사례

### [GH-X-ST/Nausicaa](../../analyses/GH-X-ST__Nausicaa.md)

- 근거: [02_Glider_Design/F_analysis/solve_step_size.py · step-size ladder → C_results/step_size_table.csv](https://github.com/GH-X-ST/Nausicaa/blob/78e75e8d1c710569ac5aff081053e34d57f5d45a/02_Glider_Design/F_analysis/solve_step_size.py)
- 학습에 쓰는 법: 유한차분 기울기(시스템 식별·설계 민감도)는 h 를 스캔해 절단·반올림 오차 사이 평탄 구간을 골라 쓴다.

