# 여러 입력 크기 결과를 O(1)/O(N)/O(NlogN)/O(N^2)/O(N^3)에 최소제곱 맞춤하고 RMS 보고 (`complexity-fit-bigo`)

- 분류: `diagnose`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개

## 사례

### [google/benchmark](../../analyses/google__benchmark.md)

- 근거: [src/complexity.cc · MinimalLeastSq, FittingCurve](https://github.com/google/benchmark/blob/7440d55e581abea0a69bc29967df8b0dd9a66b97/src/complexity.cc)
- 학습에 쓰는 법: 개체 수·지평선 길이에 따라 환경 스텝 시간이 몇 차로 늘어나는지 확인(N^2 충돌 검사 등 발견)
- 함정: 캐시 계층 경계(L1→L2→DRAM)에서 기울기가 바뀌어 단일 BigO 맞춤이 어긋남

