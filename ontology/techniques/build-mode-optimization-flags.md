# 빌드 모드별 최적화 플래그(standard -O1, release -O3, release_native -O3 -march=native) (`build-mode-optimization-flags`)

- 분류: `codegen`
- 병목: `developer-time`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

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

