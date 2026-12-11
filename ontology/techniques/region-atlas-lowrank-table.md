# 정의역을 해석적 경계로 영역 분할 후 영역별 표를 저랭크 SVD(r=20) + 모드별 3차 Hermite로 압축, 특이 패치만 원 모델로 (`region-atlas-lowrank-table`)

- 분류: `model-reduction`
- 병목: `cache-miss`, `memory-capacity`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [CoolProp/CoolProp](../../analyses/CoolProp__CoolProp.md)

- 근거: [Web/coolprop/SVDSBTL.rst · Region atlas / Per-region SVD / critical patch](https://github.com/CoolProp/CoolProp/blob/fde5289a2d1cdc1eebabc7f2837bcac6adda8f3c/Web/coolprop/SVDSBTL.rst), [dev/bench_svdsbtl_ph.cpp · (벤치)](https://github.com/CoolProp/CoolProp/blob/fde5289a2d1cdc1eebabc7f2837bcac6adda8f3c/dev/bench_svdsbtl_ph.cpp)
- 효과: claim: ~300-400 ns/probe, 디스크 7~14 MB; source: Web/coolprop/SVDSBTL.rst; conditions: Apple Silicon, batched fast_evaluate, 임계 패치 밖
- 학습에 쓰는 법: 2D 이상 표(공력 계수 등)를 저랭크로 압축해 GPU 공유메모리·L2에 올리고, 특이 구간만 원 모델
- 함정: 카스프(임계점)는 저랭크로 표현 불가 → 사각 패치만 원 백엔드로 폴백
- 함정: 수십 배 범위 물성은 로그 변환 후 SVD
- 함정: 메모리 캐시 크기 상한(SVDSBTL_SURFACE_CACHE_MAX_SIZE_MB=512) 필요

```
represented as a rank-r SVD of a dense N_h x N_p (default 200 x 800, r = 20) sample grid
Density and transport properties use a log transform (rho = exp(sum_k S_k U_k V_k))
```

