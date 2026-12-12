# Array API(array_api_compat) 네임스페이스 디스패치로 같은 알고리즘 코드를 NumPy/PyTorch/CuPy(CUDA)에서 실행 (`array-api-backend-dispatch`)

- 분류: `gpu-residency`
- 병목: `compute-bound`, `developer-time`
- 사용 저장소: 1개

다른 이름: Array API(array_api_compat) 네임스페이스 디스패치로 같은 알고리즘 코드를 NumPy/PyTorch/CuPy(CUDA)에서 실행, NumPy 경로 오버헤드 측정(-1.5%)

## 사례

### [wilsonrljr/sysidentpy](../../analyses/wilsonrljr__sysidentpy.md)

- 근거: [sysidentpy/_lib/_array_api.py · get_namespace / _get_namespace_and_device / _lstsq(SVD fallback)](https://github.com/wilsonrljr/sysidentpy/blob/486612c9fa4f9f1c8f50f98ce375a651958320c5/sysidentpy/_lib/_array_api.py), [sysidentpy/_config.py · config_context(array_api_dispatch=...)](https://github.com/wilsonrljr/sysidentpy/blob/486612c9fa4f9f1c8f50f98ce375a651958320c5/sysidentpy/_config.py)
- 효과: claim: FROLS fit 25,000 샘플 PyTorch CUDA 37.9배, CuPy 30.2배, PyTorch CPU 1.61배; source: docs/en/user-guide/how-to/array-api-benchmark.md; conditions: RTX 3080 Ti, degree 4
- 학습에 쓰는 법: 보조 수치 코드(시스템 식별·회귀·후처리)를 Array API 로 써서 학습 텐서가 GPU 에 있을 때 복사 없이 같은 장치에서 처리.
- 함정: 작은 데이터(1,000)는 3.6배에 그침 — 행렬 연산이 지배할 때만 이득
- 함정: SciPy 의존 기능은 NumPy 네임스페이스 강제(_require_numpy_namespace)

