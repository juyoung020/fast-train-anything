# PsuAeroacoustics/OpenCOPTER

- 커밋 `063a1424`, D(ldc), MIT, 별 36. 다중 로터 공력: 블레이드 요소 + Huang–Peters 유입 + 자유 후류.
- relevance: partial — CPU SIMD 레이아웃·축소 유입 모델 재료.

## 속도 주장
없음("fast and efficient" 문구, `-native` 빌드가 "large performance gains" 가능하다는 서술만).

## 기법
### 1. 8폭 청크 AoSoA (`chunked-aosoa-autovec`)
```d
enum size_t chunk_size = 8;
alias Chunk = double[chunk_size];
immutable actual_radial_elements = radial_elements%chunk_size == 0 ? radial_elements
    : radial_elements + (chunk_size - radial_elements%chunk_size);
```
- `wake.d`, `bladeelement.d` 모두 `Chunk` 단위 슬라이스 연산 → 자동 벡터화. README: 자동 벡터화를 "judiciously" 쓰도록 설계.

### 2. SLEEF 벡터 초월함수 (`vector-math-library`)
- `math/trigonometry.d::acos` — AVX2면 `Sleef_finz_acosd4_u10avx2` 4폭×2, 아니면 SSE4 2폭.

### 3. 유한상태 유입 ROM (`finite-state-inflow-rom`, `factor-apply-split`)
- `inflow/huangpeters/system.d` — `LAPACKE_dgetrf` + `cblas_dgemm`로 L⁻¹M·QS 행렬 사전 계산.

### 4. @nogc 핫 경로 (`nogc-hot-path`), MPI 케이스 병렬 (`seeded-independent-run-pool`)

## 검증
- HART II 실험 비교 플롯(수동). 자동 테스트·성능 측정 없음.

## 반면교사
- 성능 주장에 수치 없음.

## 출처
- https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/source/opencopter/config.d
- https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/source/opencopter/memory.d
- https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/source/opencopter/wake.d
- https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/source/opencopter/math/trigonometry.d
- https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/source/opencopter/inflow/huangpeters/system.d
- https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/README.md
