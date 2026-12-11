# byuflowlab/flightlab 분석

- 저장소: https://github.com/byuflowlab/flightlab
- 분석 커밋: `5423d4f472c831121f45c6750f760359cd3d8cb8`
- 관련도: `partial`
- 분야: `aerodynamics`, `aircraft-design`, `flight-dynamics`, `education-reference`

## 요약

BYU ME 415 항공기 설계 강의를 위한 Python 공력·안정성·추진 해석 패키지이다. Julia `VortexLattice.jl`의 정상 VLM을 순수 NumPy/SciPy로 이식하면서 메모리 상한 청킹 벡터화, 단일 LU 다중 우변 풀이, 순환+5개 미분 동시 Biot-Savart 축약, 의존성 그룹 기반 버전 캐시 및 AVL 3.52 오프라인 기준 대조 검증을 깔끔하게 구현했다.

## 핵심 성능 기법

### 1. 32 MiB 메모리 상한 청킹 벡터화 VLM 조립 (`memory-bounded-chunked-vlm`)
- 근거: [`flightlab/vlm/induced.py`](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/vlm/induced.py) (`_chunk_rows`, `_ring_block`, `influence_coefficients`)
- `VortexLattice.jl`처럼 공유변을 재사용하는 스칼라 루프 대신 각 와류 링을 독립 평가해 Python 루프를 제거하고 NumPy 벡터화를 극대화했다. 동시에 `_CHUNK_BYTES = 32 << 20` 상한으로 수신점 행을 청킹해 대형 패널에서 `(m, N, 3)` 중간 텐서 메모리 폭증을 방지한다.

### 2. 순환과 5개 안정성 미분의 단일 기하 패스 동시 축약 (`batched-primal-derivative-contraction`)
- 근거: [`flightlab/vlm/nearfield.py`](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/vlm/nearfield.py) (`_stack_gamma`, `near_field_forces`), [`flightlab/vlm/induced.py`](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/vlm/induced.py) (`induced_velocity`)
- 원시 순환 `gamma`와 5개 미분(`alpha`, `beta`, `p`, `q`, `r`)을 `(6, N)` 배열 `G`로 쌓아 `induced_velocity`에 한 번만 넘기고, 청크당 계산한 기하 영향 텐서 `Vb`에 `np.einsum("mnk,gn->gmk", Vb, Gj)`를 적용해 기하 Biot-Savart 평가 횟수를 6분의 1로 줄인다.

### 3. 단일 LU 분해 재사용 (`factor-apply-split`) & 대칭 경상 패널 절반화 (`mirror-symmetry-panel-halving`)
- 근거: [`flightlab/vlm/analyses.py`](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/vlm/analyses.py) (`steady_analysis`)
- `scipy.linalg.lu_factor(system.AIC)`를 한 번만 수행하고 원시 우변과 5개 미분 우변에 `lu_solve`를 재사용한다. 또한 종축 해석 시 `symmetric=True`로 X-Z 평면 경상 이미지를 사용해 패널 수를 절반으로 줄인다.

### 4. 파라미터 그룹 버전·의존성 캐시 + 디스크 캐시 (`dependency-versioned-result-cache`)
- 근거: [`flightlab/cache.py`](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/cache.py) (`Watched`, `WatchedDict`, `mode`, `_disk_key`)
- 파라미터 그룹마다 전역 단조 버전 번호를 관리하고 동일 값 재대입(`_same`)은 버전을 올리지 않는다. 분석 메서드에 `@mode("wing", ...)`로 읽는 그룹을 선언해, 예컨대 배터리 질량 변경 시 공력 VLM 재계산을 건너뛰며 선택적 SHA-256 키 디스크 캐시도 제공한다.

### 5. NeuralFoil 일괄 대리모델 평가 및 `.dat` 파싱 캐시 (`neural-surrogate-batch-eval`)
- 근거: [`flightlab/foil.py`](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/foil.py) (`aero`, `_load_file`)
- `alpha`, `Re`, `n_crit`, `xtr`를 브로드캐스트 후 1D 평탄화해 NeuralFoil에 일괄 전달하고, 번들 익형 파일 파싱은 `functools.lru_cache(maxsize=None)`로 캐시한다.

## 검증 및 수치 안정성

- [`tests/test_avl_verification.py`](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/tests/test_avl_verification.py) & [`docs/avl-verification.md`](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/docs/avl-verification.md): AVL 3.52 기준 출력 JSON(`tests/data/avl_reference.json`)과 오프라인 CI 대조. 익면 간 유한 코어(`max(1e-3, 0.05 * chord)`) 덕분에 후류 근접 꼬리날개에서 28패널만으로 수렴한다(코어 없는 AVL은 140패널 필요).
- [`pyproject.toml`](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/pyproject.toml): `filterwarnings = ["error::RuntimeWarning"]`로 0나눗셈·NaN 경고를 테스트 실패로 승격하고, `_safe_div`로 분기 없는 0나눗셈 방어를 구현했다.
