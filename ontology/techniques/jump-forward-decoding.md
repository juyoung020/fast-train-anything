# 문법 상태가 다음 문자열을 유일하게 정하면 모델 디코드 없이 바로 붙이고, 경계 토큰은 재토큰화로 롤백 (`jump-forward-decoding`)

- 분류: `speculative-decoding`
- 병목: `latency-bound`, `postprocessing-cost`
- 사용 저장소: 1개

## 사례

### [mlc-ai/mlc-llm](../../analyses/mlc-ai__mlc-llm.md)

- 근거: [cpp/serve/engine_actions/batch_jumpforward.cc · BatchJumpForwardActionObj (FindJumpForwardString, RetokenizeWithNewString)](https://github.com/mlc-ai/mlc-llm/blob/ca6274826acda36fc87c9f40218a8819318ff6bb/cpp/serve/engine_actions/batch_jumpforward.cc)
- 학습에 쓰는 법: JSON·함수 호출 형식 행동을 내는 에이전트 RL 롤아웃에서 형식이 강제하는 토큰을 모델 호출 없이 채운다
- 함정: 다른 토큰의 접두사인 마지막 토큰은 다음 디코드에서 롤백되며 분포를 흐리므로 빼고 붙인다(주석)
- 함정: logprob 를 요청하면 적용 안 함

```
auto jump_forward_str = mstate->grammar_matcher->FindJumpForwardString();
...
RetokenizeWithNewString(mstate, jump_forward_str, MAX_ROLLBACK_TOKENS_);
// Commit new tokens (kv cache is handled in the next decode)
```

