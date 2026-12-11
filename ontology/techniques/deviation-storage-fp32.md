# 값을 기준값과의 편차로 저장해 FP32 유효숫자 보존(f_q − w_q, T − T0) (`deviation-storage-fp32`)

- 분류: `precision`
- 병목: `numerical-drift`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [tangency-labs/fieldcraft](../../analyses/tangency-labs__fieldcraft.md)

- 근거: [crates/lbm-gpu/src/lbm.wgsl · header comment: h_q = f_q − w_q](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/crates/lbm-gpu/src/lbm.wgsl)
- 효과: claim: CPU f64 대비 속도장 2e-5, 밀도 1e-6, 벽 힘 5e-5 허용오차 안; source: docs/manual/fluid/gpu.md; conditions: lavapipe 실측 2–5e-6에 여유
- 학습에 쓰는 법: GPU FP32 시뮬에서 상태를 평형·초기값 대비 편차로 저장하면 FP64 없이 정밀도를 지킨다(relative-coordinates 와 같은 계열).
- 함정: 힘처럼 큰 두 값의 작은 차이(항력)는 상대오차가 2e-5~6e-5로 커진다.
- 함정: 모든 규칙을 편차 형태로 다시 써야 한다(가중치 몫은 호스트가 더함).

```
// Single precision, with every population stored as its deviation from the weight, h_q = f_q − w_q
// (Krüger et al. 2017, §13.3.4: the deviations are small, so f32 keeps their digits instead of
// the weight's): ρ = 1 + Σ h, momentum Σ h c (Σ w c = 0), and every rule below is written for h.
```

