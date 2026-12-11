# 문법 컴파일 시 파서 상태별로 문맥 무관하게 정해지는 수락·거부 토큰을 미리 계산(작은 쪽만 저장 또는 비트셋), 디코드 때는 문맥 의존 '불확실' 토큰만 검사 (`adaptive-token-mask-cache`)

- 분류: `preprocessing-reduction`
- 병목: `gpu-idle`, `postprocessing-cost`, `preprocessing-cost`
- 사용 저장소: 1개

## 사례

### [mlc-ai/xgrammar](../../analyses/mlc-ai__xgrammar.md)

- 근거: [cpp/compiled_grammar_impl.h · AdaptiveTokenMask (StoreType kAccepted, kRejected, kAcceptedBitset)](https://github.com/mlc-ai/xgrammar/blob/e9413e1acf88f24c28e11cc9f31862b8411ae19f/cpp/compiled_grammar_impl.h)
- 학습에 쓰는 법: 형식 제약 행동(JSON 도구 호출)을 내는 에이전트 RL 롤아웃에서 마스크 계산을 미리 해 두어 GPU 디코드 스텝 사이 CPU 대기를 줄인다(행동 마스크 일반에도 적용 — 상태별 유효 행동 집합 사전 계산)
- 함정: 인덱스는 토큰 id 가 아니라 정렬된 어휘(sorted_decoded_vocab) 순서 — 마스크 생성 시 변환 필요
- 함정: 컴파일 비용이 크므로 문법별 캐시(compiled grammar 재사용)가 전제

```
// Accepted: tokens that can be determined by the current ParserState to be acceptable
// Rejected: tokens that can be determined by the current ParserState to be unacceptable
// Uncertain: tokens that need the state of the parent ParserStates to determine if acceptable
enum class StoreType { kAccepted = 0, kRejected = 1, kAcceptedBitset = 2 };
```

