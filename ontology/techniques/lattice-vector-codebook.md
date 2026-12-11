# E8 격자(+1/4 이동) 기반 8차원 벡터 코드북 — 절댓값 256개만 저장하고 부호 7비트·패리티는 비트 연산으로 복원(2^16 코드를 1KB 테이블로) (`lattice-vector-codebook`)

- 분류: `quantization`
- 병목: `cache-miss`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [Cornell-RelaxML/quip-sharp](../../analyses/Cornell-RelaxML__quip-sharp.md)

- 근거: [lib/codebook/latticee8_padded12.py · get_full_grid / E8P12_codebook](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/codebook/latticee8_padded12.py), [quiptools/quiptools_e8p_gemv.cu · mask_lop3 / add_as_half2](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/quiptools/quiptools_e8p_gemv.cu)
- 효과: claim: 2비트 7B 디코드 176 tok/s (FP16 57.7); source: README.md; conditions: RTX 6000 Ada
- 학습에 쓰는 법: 극저비트(2비트) 모델 압축에서 스칼라 양자화 대신 고차원 격자 벡터 양자화가 같은 비트에서 오차가 작다
- 함정: 코드북 테이블은 L1/상수 캐시에 들어갈 만큼 작아야 함 — 큰 코드북(AQLM 2^16 항목)은 디코드가 느림
- 함정: Hessian 계산은 FP64 누적(README) — FP64 느린 GPU 에서는 오래 걸림

```
s = b; s = s ^ (s >> 4); s = s ^ (s >> 8); s = s ^ (s >> 16);   // 부호 패리티
uint32_t x = codebook_abs[(a >> 0) & 255];
x = x ^ ((s & 0x11111111) * 14);                                  // 부호 뒤집기
uint32_t w00 = add_as_half2(mask_lop3(x << 4, XMASK, WMASK), o);  // 니블 → half2
```

