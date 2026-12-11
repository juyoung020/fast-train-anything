# 어휘를 사전순 정렬해 이전 토큰과의 최장 공통 접두사(LCP)만큼 파서 상태를 유지하고 다른 부분만 롤백·재매칭 (`sorted-vocab-prefix-sharing`)

- 분류: `algo-selection`
- 병목: `algorithmic-complexity`, `preprocessing-cost`
- 사용 저장소: 1개

## 사례

### [mlc-ai/xgrammar](../../analyses/mlc-ai__xgrammar.md)

- 근거: [cpp/grammar_compiler.cc · uncertain token loop (lcp_len, PopLastStates)](https://github.com/mlc-ai/xgrammar/blob/e9413e1acf88f24c28e11cc9f31862b8411ae19f/cpp/grammar_compiler.cc)
- 학습에 쓰는 법: 많은 문자열 후보를 같은 오토마톤으로 검사할 때 정렬 + LCP 재사용으로 비용을 공통 접두사만큼 줄인다

```
// Many tokens may contain the same prefix, so we will avoid unnecessary matching
// by finding the longest common prefix with the previous token.
if (lcp_len > prev_matched_size) {        // Case 1. prefix already rejected -> reject
} else if (lcp_len < prev_matched_size) { // Case 2. rollback
    PopLastStates(prev_matched_size - lcp_len);
```

