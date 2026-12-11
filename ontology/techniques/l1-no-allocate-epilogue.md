# 에필로그 출력 저장에 .L1::no_allocate 캐시 힌트(재사용 없는 쓰기로 L1 오염 방지) (`l1-no-allocate-epilogue`)

- 분류: `memory-layout`
- 병목: `cache-miss`
- 사용 저장소: 1개

## 사례

### [gau-nernst/learn-cuda](../../analyses/gau-nernst__learn-cuda.md)

- 근거: [02_matmul_sm100/README.md · v7c (`.L1::no_allocate` epilogue)](https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/02_matmul_sm100/README.md)
- 효과: claim: 1316 → 1326 TFLOPS; source: 02_matmul_sm100/README.md; conditions: B200 4096^3
- 학습에 쓰는 법: 한 번 쓰고 안 읽는 출력(로그 확률, 롤아웃 버퍼 쓰기)에 스트리밍 캐시 힌트

