# 생성 C 코드를 Debug 대신 Release(Ninja+clang)로 빌드 (`build-mode-optimization-flags`)

- 분류: `codegen`
- 병목: `developer-time`, `instruction-throughput`
- 사용 저장소: 3개

다른 이름: 릴리스 opt-level 3 + fat LTO + codegen-units 1, 개발 빌드는 의존성만 opt 3 / 빌드 모드별 최적화 플래그(standard -O1, release -O3, release_native -O3 -march=native) / 생성 C 코드를 Debug 대신 Release(Ninja+clang)로 빌드

## 사례

### [meco-group/CCTA-impact-2026](../../analyses/meco-group__CCTA-impact-2026.md)

- 근거: [impact_tutorial/design5.py · rockit.GlobalOptions.set_cmake_build_type('Release')](https://github.com/meco-group/CCTA-impact-2026/blob/415bf1aa33a5ad2141e480be68cc8b949379a965/impact_tutorial/design5.py), [impact_tutorial/README.md · Step 3: On the runtime statistics](https://github.com/meco-group/CCTA-impact-2026/blob/415bf1aa33a5ad2141e480be68cc8b949379a965/impact_tutorial/README.md)
- 학습에 쓰는 법: 코드 생성한 동역학·솔버를 학습 루프에 붙일 때 빌드 타입을 꼭 Release 로 확인한다.

```
rockit.GlobalOptions.set_cmake_flags(['-G','Ninja','-DCMAKE_C_COMPILER=clang','-DCMAKE_CXX_COMPILER=clang'])
rockit.GlobalOptions.set_cmake_build_type('Release')
```

### [meco-group/impact](../../analyses/meco-group__impact.md)

- 근거: [impact/mpc.py · MPC.export(mode='standard')](https://github.com/meco-group/impact/blob/f658034303766f73b92fe3517a38b0f7e50bb945/impact/mpc.py)
- 학습에 쓰는 법: 생성 코드 기반 환경·제어기를 학습 서버에서 돌릴 땐 release_native 로, 제출·배포본은 release 로 나눠 빌드한다.
- 함정: 기본값이 -O1 이라 명시하지 않으면 최적화가 덜 된 상태로 배포된다
- 함정: -march=native 는 배포 대상 CPU 가 다르면 깨진다

```
if mode == 'standard':   optimization_compilation_flags = ['-O1']
elif mode == 'debug':    optimization_compilation_flags = ['-g']
elif mode == 'release':  optimization_compilation_flags = ['-O3']
elif mode == 'release_native': optimization_compilation_flags = ['-O3', '-march=native']
```

### [wesfly/kestrel](../../analyses/wesfly__kestrel.md)

- 근거: [Cargo.toml · [profile.release] lto = "fat", codegen-units = 1; [profile.dev.package."*"] opt-level = 3](https://github.com/wesfly/kestrel/blob/86cba907d341b50336ea6e04e205edf29f24d021/Cargo.toml)
- 학습에 쓰는 법: Rust/C++ 시뮬 커널은 배포·학습용 빌드에 LTO+단일 코드젠 단위, 개발 루프는 의존성만 최적화해 빌드 속도 유지.
- 함정: fat LTO·codegen-units 1 은 빌드 시간이 길어짐 — 개발은 dynamic_linking 기능

