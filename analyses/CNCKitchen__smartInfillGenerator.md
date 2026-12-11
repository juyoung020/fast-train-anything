# CNCKitchen/smartInfillGenerator

- 커밋 `32e368c8`, Rust(네이티브 rayon + WASM simd128), AGPL-3.0. 3D 프린트 인필 최적화용 복셀 FEM 엔진.
- relevance: core. 행렬 없는 다중격자 CG 의 CPU·SIMD·스레드 최적화가 실측과 함께 기록돼 있다. 음의 결과(혼합 정밀도로 가기 전 f32 실패)도 남아 있다.

## 속도 주장 표
| 주장 | 값 | 하드웨어 | 출처 |
|---|---|---|---|
| 1.05 M 셀 / 3.26 M DOF 정적 해석 | 0.88 s (MGCG 8회) | 9800X3D 16T | PHASE1_RESULTS.md |
| 같은 문제를 WASM 1스레드로 | 4.95 s | Node 24 simd128 | PHASE1_RESULTS.md |
| 솔버 개선 4종(결과 비트 동일, 반복 수 동일) | regbench 16.3 → 6.7 s (2.42×), Benchy 1 M 68.6 → 27.1 s | 16T | CHANGELOG.md |
| 대칭 KE 열 누적 | AVX2 1.53×, wasm 은 행 형태가 1.26× | — | CHANGELOG.md, mg.rs |
| 반축 조대화 | 1 M 판 2.74 → 1.93 s, 빔 묶음 2.5–6× | — | CHANGELOG.md |

## 기법
1. **2단계 슬랩 scatter** (`two-phase-slab-scatter`, thread-sync-reduction): 짝수 z-슬랩을 동시에, 그다음 홀수 슬랩을 동시에 돈다. 같은 단계 슬랩은 셀 2개 이상 떨어져 있어 노드를 공유하지 않으므로 원자 연산·락이 필요 없다. 이전 8색 패스를 2단계로 바꿔 join 이 8회에서 2회로 줄고 캐시 지역성도 좋아졌다.
```rust
for phase in 0..2 {
    let slabs: Vec<&Vec<u32>> = self.slabs.iter().skip(phase).step_by(2).collect();
    par::for_each(&slabs, |slab| { for &ci in slab.iter() { unsafe { self.apply_cell_both::<COLUMN>(ci as usize, x, &ys) }; } });
}
```
2. **죽은 블록 건너뛰기** (`live-block-skip`): 16-노드 블록 단위 활성 플래그. 셸 형상에서 약 35 % 빨라졌다.
3. **혼합 정밀도** (`mixed-precision-refinement`): 바깥 CG 는 f64, V-cycle 은 f32, 내적은 f64 누적. 시간 +20 % 로 수렴을 되찾았다.
4. **타깃별 커널 형태** (`target-gated-kernel-form`): `KERNEL_COLUMN` 을 cfg(target_arch) 로 고른다.
5. **평활 융합** (`fused-smoother-pass`): 체비쇼프 한 스텝을 한 패스로 처리하고, Dinv 는 대칭 6개 값만 압축 저장한다.
6. **반축 조대화** (`semicoarsening`), **웜 스타트** (`solver-warm-start`, lmax 추정 power iteration 도 콜드 8회 → 웜 3회).
7. **병렬 추상층** (`unified-par-layer`): rayon/순차를 같은 경로로 처리하고, 리덕션은 이 층을 거치지 않는다.

## 검증·측정
- 행렬 없는 apply 를 조립한 밀집 행렬과 대조, MGCG 를 직접 해와 1e-6 으로 대조, 패치 테스트 1e-8, 티모셴코 비교와 세밀화 단조 수렴 단언.
- regbench (`ci-perf-gate`): 품질 Q 가 ±0.5 % 를 넘으면 실패, 시간·반복 수 I 는 기준선 대비 보고만 한다. preflight.mjs 가 push 전 게이트.
- solvebench 가 살아 있는/죽은 DOF 집계와 커널 마이크로 타이밍을 남긴다. 프로파일 분포는 평활 65 %, 잔차 12 %, f64 연산자 9 %, 최세밀 단계 88 %.

## 반면교사
- 처음에 전부 f32 로 쓰자 세밀화할수록 더 뻣뻣해졌다(상쇄 잡음, κ ∝ (L/h)²). 정밀도를 내리기 전에 수렴 차수 테스트부터 걸어야 한다.

## 출처
- https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/crates/filasim-core/src/mg.rs
- https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/crates/filasim-core/src/par.rs
- https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/crates/filasim-core/src/bin/regbench.rs
- https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/PHASE1_RESULTS.md
- https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/CHANGELOG.md
