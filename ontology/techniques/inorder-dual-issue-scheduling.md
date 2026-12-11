# 인오더 코어(Cortex-A53/A55)용 64비트 분할 로드·FMLA 교차 배치 (`inorder-dual-issue-scheduling`)

- 분류: `simd-intrinsics`
- 병목: `instruction-throughput`, `latency-bound`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [Tencent/ncnn](../../analyses/Tencent__ncnn.md)

- 근거: [docs/developer-guide/arm-a53-a55-dual-issue.md · A53 practical guide](https://github.com/Tencent/ncnn/blob/e5cf8b5fc6eef88c1bd91959ca2d17f5fcc3bc8c/docs/developer-guide/arm-a53-a55-dual-issue.md)
- 학습에 쓰는 법: 저가 보드(라즈베리파이 A53/A76 혼재)에서 손 어셈블리 커널을 쓸 때 코어별 스케줄 분리
- 함정: A53은 128비트 벡터 로드가 fmla와 이중 발행 불가(2 cycle 대기), fmla 4번째 사이클엔 로드 금지
- 함정: A55는 nop 요령이 불필요 — 코어마다 스케줄이 다름

```
ldr     d0, [r0]        // v0 하위 64비트, 1 cycle
fmla
ldr     x23, [r0, #8]   // 상위 64비트를 정수 레지스터로, fmla와 이중 발행
fmla
add     r0, r0, #16     // 포인터 갱신도 이중 발행
fmla
ins     v0.d[1], x23    // 다음 로드와 이중 발행
```

