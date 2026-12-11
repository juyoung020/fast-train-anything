# NumPy 구현을 정의로, C 커널을 가속기로 — 버전 붙은 C ABI·ctypes 로딩·컴파일러 없으면 참조로 후퇴 (`native-c-abi-kernels-numpy-reference`)

- 분류: `codegen`
- 병목: `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PINNeAPPle-Labs/PINNeAPPle](../../analyses/PINNeAPPle-Labs__PINNeAPPle.md)

- 근거: [pinneapple_core/native/csrc/kernels.c · jacobi_2d](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/pinneapple_core/native/csrc/kernels.c), [changelog.d/native-backends.added.md · pp_abi_version](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/changelog.d/native-backends.added.md)
- 효과: claim: 반복 커널에서 NumPy 대비 5.6–15.7× (중앙값); source: benchmarks/_out/native_backend.md; conditions: Apple arm64, 129/513 격자
- 학습에 쓰는 법: 파이썬 환경 핫루프를 C ABI 커널로 옮기되 NumPy 판을 정답·대체 경로로 유지.
- 함정: -fno-fast-math로 참조와 기계 엡실론 수준 일치 유지(Laplacian은 비트 일치)
- 함정: 감쇠 Jacobi omega>1은 첫 실행에서 inf로 발산 → 범위를 계약에 넣음

```
Build: cc -O3 -fPIC -shared -std=c11 -fno-fast-math
AbiVersionMismatch refuses a library built for another version
PINNEAPPLE_NATIVE=0 opts out ... a machine without one gets the NumPy reference with the reason
```

