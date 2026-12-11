# 다음 GEMM이 필요로 하는 FP8 피연산자(행 우선 + 전치)를 레지스터에 타일이 있을 때 에필로그에서 바로 써서 별도 양자화·전치 패스 제거 (`epilogue-quantize-dual-layout`)

- 분류: `kernel-fusion`
- 병목: `memory-bandwidth`, `memory-roundtrip`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [KellerJordan/modded-nanogpt](../../analyses/KellerJordan__modded-nanogpt.md)

- 근거: [track_1_short/perf/kernels/mlp.py · linear_relu_square_kernel (EMIT_F8, EMIT_T constexpr)](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/perf/kernels/mlp.py)
- 효과: claim: 별도 전치 패스는 대역폭 최적이어도 실행당 +10.7 s 측정; source: track_1_short/perf/kernels/mlp.py; conditions: 8xH100 스피드런 1회
- 학습에 쓰는 법: 저정밀 학습에서 양자화·전치는 독립 커널로 두지 말고 생산자 GEMM 에필로그에 붙인다.
- 함정: constexpr 플래그로 안 쓰는 에필로그를 죽은 코드로 제거해야 레지스터 압력이 안 늘어난다.

