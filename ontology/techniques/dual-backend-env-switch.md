# numpy/순수 파이썬 배열 백엔드를 환경변수로 강제 선택해 양쪽 모두 테스트 (`dual-backend-env-switch`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [gfo-project/Gradient-Free-Optimizers](../../analyses/gfo-project__Gradient-Free-Optimizers.md)

- 근거: [src/gradient_free_optimizers/_array_backend/__init__.py · GFO_ARRAY_BACKEND](https://github.com/gfo-project/Gradient-Free-Optimizers/blob/a34e2f106f1a1709652951c9b3a55af3d7b880cc/src/gradient_free_optimizers/_array_backend/__init__.py)
- 학습에 쓰는 법: 빠른 경로(GPU/네이티브)와 참조 경로를 환경변수로 강제 선택할 수 있게 해 CI 에서 둘 다 돌리고, 운영에서는 다운그레이드를 오류로.
- 함정: 조용한 다운그레이드(빠른 백엔드 없을 때 느린 경로로) 를 오류로 바꾸는 고정 옵션 필요

```
Set ``GFO_ARRAY_BACKEND=pure`` to exercise the pure Python backend even when
NumPy is installed. ... ``GFO_ARRAY_BACKEND=numpy`` pins the NumPy backend and turns a missing NumPy
into an error instead of a silent downgrade.
```

