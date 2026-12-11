# PyFR/PyFR

- 분야: 고차 Flux Reconstruction 비정상 CFD / 백엔드 CUDA·HIP·Metal·OpenCL·OpenMP

## 속도 주장
- 저장소 안 정량 수치는 이번 조사에서 확인 못 함 (논문·Gordon Bell 등에 있음, 추정)

## 속도를 낸 방법 — 별표 목록 중 GPU 기법이 가장 깊음
1. **템플릿 DSL → 백엔드별 커널 생성**: 물리 커널은 Mako 템플릿(예: `pyfr/solvers/euler/kernels/tflux.mako`의 `<%pyfr:kernel ...>`, `% for i,j in pyfr.ndrange(ndims,nvars)`로 완전 언롤). `pyfr/backends/cuda/generator.py::CUDAKernelGenerator`가 `__restrict__`, launch bounds, 공유메모리 배치를 붙여 CUDA 소스 생성 → `cuda/compiler.py`가 NVRTC 컴파일·캐시. 차원 수·변수 수·정밀도(`fpdtype_t`)가 상수로 박혀 레지스터에 올라감
2. **상수 연산자 행렬 전용 matmul 생성 + 자동 튜닝** (`pyfr/backends/cuda/gimmik.py`): GiMMiK가 행렬 값을 코드에 직접 박은 PTX/CUDA matmul 후보를 만들고(`gimmik-nkerns` 기본 10개) 각각 `gimmik-nbench` 기본 5회 실측해 최속 선택, 키 (행렬 id, α, β, 정렬, n)로 캐시. 'const' 태그 없으면 `NotSuitableError` → cuBLASLt(`cublaslt.py`)
3. **CUDA Graph** (`cuda/driver.py`의 `cuGraphCreate`/`cuGraphAddKernelNode`, `cuda/base.py::run_graph`): 한 스텝 커널 묶음을 녹화·재생

## 검증
- 저장소 안 테스트는 얇음, 예제 케이스는 별도 저장소 PyFR-Test-Cases
