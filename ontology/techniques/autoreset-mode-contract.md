# 자동 리셋 시점 계약(NEXT_STEP / SAME_STEP / DISABLED) 명시 (`autoreset-mode-contract`)

- 분류: `training-loop`
- 병목: `correctness-risk`
- 사용 저장소: 1개

## 사례

### [Farama-Foundation/Gymnasium](../../analyses/Farama-Foundation__Gymnasium.md)

- 근거: [gymnasium/vector/vector_env.py · AutoresetMode](https://github.com/Farama-Foundation/Gymnasium/blob/87e6a07ddda432501f58c50c830cd0c6bb68f19b/gymnasium/vector/vector_env.py)
- 학습에 쓰는 법: 벡터 환경과 학습 루프가 같은 자동 리셋 의미를 쓰도록 모드를 확인·고정한다(GAE 경계 오류 방지).
- 함정: NEXT_STEP 기본: 종료 다음 step 호출이 리셋 스텝이라 그 전이를 버퍼에서 제외해야 함 - 학습 루프가 모드를 모르면 잘못된 전이 학습

