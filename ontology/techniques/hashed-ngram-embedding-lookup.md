# n-gram 토큰을 층별 곱수와 XOR 로 섞어 헤드마다 다른 소수로 mod 한 해시 주소로 임베딩 조회 — 계산 대신 O(1) 메모리 룩업 (`hashed-ngram-embedding-lookup`)

- 분류: `model-reduction`
- 병목: `compute-bound`
- 사용 저장소: 1개

## 사례

### [deepseek-ai/Engram](../../analyses/deepseek-ai__Engram.md)

- 근거: [engram_demo_v1.py · NgramHashMapping._get_ngram_hashes, find_next_prime](https://github.com/deepseek-ai/Engram/blob/fb7f84a21f91223715394a33a1dc24bbfb7f788e/engram_demo_v1.py)
- 학습에 쓰는 법: 정적 패턴은 계산 대신 해시 룩업으로, 주소 결정성 덕에 프리페치 가능.
- 함정: 데모 해시는 numpy(CPU) — 운영은 TileKernels engram_hash 커널.

```
mix = (tokens[0] * multipliers[0])
for k in range(1, n):
    mix = np.bitwise_xor(mix, tokens[k] * multipliers[k])
head_hash = mix % mod
```

