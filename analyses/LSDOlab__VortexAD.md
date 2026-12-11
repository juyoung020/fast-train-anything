# LSDOlab/VortexAD

- 커밋 `f8df3414`, Python/CSDL, LGPL-3.0. 퍼텐셜 유동 패널법·VLM, 수반 자동 미분. relevance: partial. 속도 주장·벤치 없음.
- 기법:
  - `hoist-geometry-invariant-aic`: 형상이 고정이면 AIC 를 한 번만 만든다.
  - `row-batched-dense-assembly`: N² 영향계수를 batch_function 으로 행 블록씩 계산해 메모리를 제한한다.
  - `pod-projected-assembly`: 전체 A 를 저장하지 않고 φᵀA 를 블록으로 누적한 뒤 축소계를 푼다.
- 검증: 단위 기저 ROM 으로 전체 차수(FOM) 해가 복원되는지 대조한다(tests/test_ROM_identity_basis.py).
- 반면교사: 메인 솔버에 주석 처리된 OLD 함수·exit()·print 가 남아 있고, phi_T 배치 크기가 2로 하드코딩돼 있다.
- 출처: https://github.com/LSDOlab/VortexAD/blob/f8df3414b06a54c5f3f1bdb7c43333636015d964/VortexAD/core/pm/source_doublet/mu_sigma_solver.py
