# openai/tiktoken

- URL: https://github.com/openai/tiktoken
- commit: `79dc2c0533685b893616c78160b5d9e40876e724`
- relevance: partial

## 개요

OpenAI BPE 토크나이저(Rust 코어). 전처리(토큰화) 비용 줄이기의 교과서 — 스레드별 정규식 복제로 락 경합 제거, GIL 해제 + 파이썬 스레드 풀, LRU 캐시 대신 어휘 자체를 캐시로, FxHash.

## 속도 주장

| 인용 | 하드웨어 | 규모 | 값 |
|---|---|---|---|
| tiktoken is between 3-6x faster than a comparable open source tokeniser | unknown | 1GB 텍스트, GPT-2 토크나이저 | 6 x speedup |

## 기법

### per-thread-clone-shared-state — 공유 정규식 객체를 스레드 수(128)만큼 복제해 스레드 ID 해시로 고름 — 내부 스크래치 락 경합 제거

- 분류 `thread-sync-reduction`, 병목 lock-contention, preprocessing-cost
- 근거: [src/lib.rs · MAX_NUM_THREADS / _get_tl_regex / hash_current_thread](https://github.com/openai/tiktoken/blob/79dc2c0533685b893616c78160b5d9e40876e724/src/lib.rs)

```
&self.regex_tls[hash_current_thread() % MAX_NUM_THREADS]
regex_tls: (0..MAX_NUM_THREADS).map(|_| regex.clone()).collect(),
```
- 함정: fancy_regex find_at 이 regex 내부 가변 스크래치에서 경합 — 'absolutely kills performance'
- 학습에 쓰는 법: 다중 스레드 전처리에서 공유 객체를 스레드별로 복제.

### offthread-native-call — Rust 호출 중 GIL 해제(py.detach) + 파이썬 ThreadPoolExecutor(num_threads=8) 배치 인코딩, rayon 은 이득 없어 제거

- 분류 `cpu-parallel`, 병목 python-overhead, preprocessing-cost
- 근거: [src/py.rs · py.detach](https://github.com/openai/tiktoken/blob/79dc2c0533685b893616c78160b5d9e40876e724/src/py.rs)
- 근거: [tiktoken/core.py · encode_batch](https://github.com/openai/tiktoken/blob/79dc2c0533685b893616c78160b5d9e40876e724/tiktoken/core.py)
- 학습에 쓰는 법: 토큰화 데이터 로더를 프로세스 대신 스레드로 병렬화.

### vocab-as-hot-cache — BPE 결과 LRU 캐시(RwLock) 대신 어휘 테이블 조회 자체를 캐시로 — 조각이 통째 토큰이면 즉시 반환

- 분류 `preprocessing-reduction`, 병목 lock-contention, preprocessing-cost
- 근거: [src/lib.rs · Caching 주석 / encode_ordinary](https://github.com/openai/tiktoken/blob/79dc2c0533685b893616c78160b5d9e40876e724/src/lib.rs)

```
// we could get rid of the cache, if we treat the set of tokens as a cache!
```
- 효과: FxHashMap 이 5-10% 이득, 단순 regex 문법이면 3배 (주석의 저자 측정)
- 함정: RwLock 캐시는 읽기만 해도 다중 스레드 성능을 떨어뜨렸다(저자 관찰)
- 학습에 쓰는 법: 전처리 캐시를 락 있는 공유 캐시로 만들기 전에 정적 테이블로 대체 가능한지 본다.

## 검증

- unit: tests/test_encoding.py — 인코딩·디코딩 왕복

## 측정 방법

- scripts/benchmark.py: 1GB 텍스트 처리량

## 반면교사

- BPE 병합을 O(mn) 벡터로 — n 이 작아 캐시 지역성이 힙보다 낫다는 의도적 선택, 큰 조각은 _byte_pair_merge_large 로 분기 (src/lib.rs)

