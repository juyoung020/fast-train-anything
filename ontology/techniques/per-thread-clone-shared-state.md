# 공유 정규식 객체를 스레드 수(128)만큼 복제해 스레드 ID 해시로 고름 — 내부 스크래치 락 경합 제거 (`per-thread-clone-shared-state`)

- 분류: `thread-sync-reduction`
- 병목: `lock-contention`, `preprocessing-cost`
- 사용 저장소: 1개

## 사례

### [openai/tiktoken](../../analyses/openai__tiktoken.md)

- 근거: [src/lib.rs · MAX_NUM_THREADS / _get_tl_regex / hash_current_thread](https://github.com/openai/tiktoken/blob/79dc2c0533685b893616c78160b5d9e40876e724/src/lib.rs)
- 학습에 쓰는 법: 다중 스레드 전처리에서 공유 객체를 스레드별로 복제.
- 함정: fancy_regex find_at 이 regex 내부 가변 스크래치에서 경합 — 'absolutely kills performance'

```
&self.regex_tls[hash_current_thread() % MAX_NUM_THREADS]
regex_tls: (0..MAX_NUM_THREADS).map(|_| regex.clone()).collect(),
```

