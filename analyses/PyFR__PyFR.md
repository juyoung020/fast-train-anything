# PyFR/PyFR 분석

## 개요
고차 Flux Reconstruction(FR) 비정상 유동 솔버(Python). 물리 커널은 Mako 템플릿 DSL로 쓰고 실행 시 CUDA/HIP/Metal/OpenCL/OpenMP 소스를 생성·컴파일한다. 읽은 커밋 `6c98fd7`.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| 저장소 안 정량 수치 없음 | - | 논문 쪽(추정) |

## 기법
1. **템플릿 DSL → 백엔드별 커널** (`pyfr/backends/cuda/generator.py::CUDAKernelGenerator`). `__restrict__`, launch bounds, 블록 1D(64)/2D(32×8), 공유메모리 배치를 생성기가 붙인다. 차원·변수 수·`fpdtype_t`가 상수로 박혀 루프가 풀린다. 학습: 보상·동역학을 DSL 한 소스로 두고 CPU/GPU 판을 같은 곳에서 뽑기.
2. **GiMMiK 상수 행렬 matmul 자동 튜닝 + 피드백** (`cuda/gimmik.py::_mul`). 생성기에 `kgen.send(kdata)`로 직전 후보의 실행시간·레지스터·로컬메모리를 돌려줘 다음 후보를 고른다. 스필이 있으면 L1 carveout을 늘린다. 후보 10개×5회 측정, 기존 최고보다 `ifac`배 빨라야 교체. 상수 아닌 행렬은 cuBLASLt로.
   ```python
   src, meta = kgen.send(kdata)
   dt = self._benchmark(lambda s: kern.exec_async(s, params), nbench=self.nbench)
   if best_kern is None or dt < ifac*best_kern[-1]: best_kern = (...)
   ```
3. **NVRTC + 디스크 캐시** (`cuda/compiler.py::CUDACompiler.build`, `pyfr/cache.py::ObjectCache`). 키 = 드라이버 버전·이름·소스·플래그 해시. 쓰기는 uuid 임시파일→rename(원자적), 128MB 넘으면 atime 순 정리. 기본 플래그 `--ftz=true --fmad=true`.
4. **CUDA Graph** (`cuda/types.py::CUDAGraph.run`). 바뀐 커널 파라미터만 `set_kernel_node_params`로 갱신하고 재녹화하지 않는다. MPI 의존성은 그래프 이벤트 노드로.
5. **보상 합 상태 누적** (`integrators/kernels/add_with_comp.mako`, `makoutil.py::twosum/fasttwosum/compadd`). RK 단계 갱신을 hi/lo 레지스터의 TwoSum으로 하고 `#pragma pyfr fp-precise`로 컴파일러 재결합을 막는다. 함정: fast-math/FMA가 보상을 무력화. 학습: FP32 GPU 시뮬의 장기 누적 드리프트를 FP64 없이 억제.
6. **PI 스텝 제어 + 안정 dt 상한 학습** (`explicit/controllers.py::ExplicitPIController`, `controllers.py::_update_dtlim`). 수락이 confirm회 이어지면 상한을 probe배, 거부되면 backoff×dt로.
7. **Morton 재번호** (`partitioners/renumber.py::ElementRenumberer`), 새 순서가 기존보다 5% 이상 나을 때만 채택.
8. **다항식 근사 함수 생성** (`makoutil.py::polyfit`).

## 검증·측정
테스트는 저장소 밖(PyFR-Test-Cases). 튜닝 측정은 출력 버퍼 저장/복원 + 무작위 입력. NVTX 주석 옵션.

## 반면교사
- 기본 `--fmad=true --ftz=true` 는 비트 재현성과 충돌 — 검증 빌드는 cflags 로 꺼야 한다.
- 적응 스텝 오차 추정이 매 스텝 `wait=True`+Allreduce 로 동기화.

## 출처
- https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/backends/cuda/gimmik.py
- https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/backends/cuda/compiler.py
- https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/backends/cuda/types.py
- https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/integrators/kernels/add_with_comp.mako
- https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/backends/base/makoutil.py
- https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/integrators/explicit/controllers.py
- https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/partitioners/renumber.py
