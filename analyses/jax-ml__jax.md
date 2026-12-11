# jax-ml/jax

## 개요
jit·grad·vmap·샤딩 변환 + XLA. 학습·GPU 시뮬 가속의 기반 프레임워크. 성능 관련 소스(pjit, 컴파일 캐시, 재계산, scan, Pallas)와 GPU 성능 문서를 선택 정독.

## 속도 주장
저장소 차원 수치 없음.

## 기법
1. **jit 전체 스텝 + C++ 캐시** — `pjit.py::_cpp_pjit`, `make_jit_cpp_cache(8192)`, fastpath 데이터.
2. **영속 컴파일 캐시** — `compilation_cache.py`(zstd/zlib), `cache_key.py`(모듈·플랫폼·XLA 플래그·옵션·장치 sha256), 오토튠 캐시 디렉터리도 저장. 신뢰 영역 경고.
3. **버퍼 기증** — `donate_argnums`.
4. **비동기 디스패치** — Array 는 future, print/float 은 동기화. 측정은 `block_until_ready`.
5. **재계산 정책** — `checkpoint_policies.dots_with_no_batch_dims_saveable`, 이름 기반, CPU 오프로드.
6. **scan unroll**.
7. **지연 숨김 스케줄러 + PGLE**, 집합 통신 결합 임계, NCCL 플래그.
8. **bf16 matmul**, **Pallas** 커널.

학습 활용: RL 학습 루프는 (1)+(3)+(4)가 기본, 재시작·스윕이 잦으면 (2), 긴 롤아웃 미분은 (5).

## 검증·측정
- 컴파일 제외 + block_until_ready 측정 원칙.

## 반면교사
- 동기화 없는 시간 측정, 루프 안 print.

## 출처
- https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/jax/_src/pjit.py
- https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/jax/_src/compilation_cache.py
- https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/jax/_src/cache_key.py
- https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/docs/gpu_performance_tips.md
- https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/docs/gradient-checkpointing.md
- https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/docs/buffer_donation.md
