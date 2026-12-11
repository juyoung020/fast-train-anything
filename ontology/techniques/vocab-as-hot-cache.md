# BPE 결과 LRU 캐시(RwLock) 대신 어휘 테이블 조회 자체를 캐시로 — 조각이 통째 토큰이면 즉시 반환 (`vocab-as-hot-cache`)

- 분류: `preprocessing-reduction`
- 병목: `lock-contention`, `preprocessing-cost`
- 사용 저장소: 1개

## 사례

### [openai/tiktoken](../../analyses/openai__tiktoken.md)

- 근거: [src/lib.rs · Caching 주석 / encode_ordinary](https://github.com/openai/tiktoken/blob/79dc2c0533685b893616c78160b5d9e40876e724/src/lib.rs)
- 효과: claim: FxHashMap 이 5-10% 이득, 단순 regex 문법이면 3배; source: src/lib.rs; conditions: 주석의 저자 측정
- 학습에 쓰는 법: 전처리 캐시를 락 있는 공유 캐시로 만들기 전에 정적 테이블로 대체 가능한지 본다.
- 함정: RwLock 캐시는 읽기만 해도 다중 스레드 성능을 떨어뜨렸다(저자 관찰)

```
// we could get rid of the cache, if we treat the set of tokens as a cache!
```

