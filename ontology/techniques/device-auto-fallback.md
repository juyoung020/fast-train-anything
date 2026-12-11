# CUDA 모듈 하나로 GPU 있으면 GPU, 없거나 구형이면 OpenMP CPU (`device-auto-fallback`)

- 분류: `multi-device`
- 병목: `developer-time`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [radarsimx/radarsimpy](../../analyses/radarsimx__radarsimpy.md)

- 근거: [CHANGELOG.md · 15.6.0 — single CUDA-enabled module; gpu_available() 구형 아키텍처 False](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/CHANGELOG.md), [tests/test_system_cpu_fallback.py · test_system_cpu_fallback](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/tests/test_system_cpu_fallback.py)
- 효과: claim: GPU 빌드의 CPU 경로 64.9 s → 0.64 s(OpenMP 추가); source: CHANGELOG.md; conditions: 같은 장면, CPU 전용 빌드 3.1 s
- 학습에 쓰는 법: 같은 환경 코드가 GPU/CPU 양쪽에서 돌게 하되 CPU 경로도 병렬·표준 수학 함수로
- 함정: GPU 빌드 호스트 코드가 CUDA 호스트용 sin/cos 를 불러 CPU 경로가 느렸음(15.6.0 에서 1.2–1.4배 개선)
- 함정: 정적 cudart 링크로 CUDA 툴킷 없는 기계에서도 import

