# 입력 조건(dtype·헤드 차원·바이어스·장치)을 각 백엔드가 not_supported_reasons 로 검사하고 우선순위 목록 첫 통과 백엔드 선택 (`backend-priority-dispatch`)

- 분류: `algo-selection`
- 병목: `developer-time`, `tensor-core-underuse`
- 사용 저장소: 2개

다른 이름: GPU 아키텍처(sm80/86/89/90/120)별로 최적 커널 경로 자동 선택 / 입력 조건(dtype·헤드 차원·바이어스·장치)을 각 백엔드가 not_supported_reasons 로 검사하고 우선순위 목록 첫 통과 백엔드 선택

## 사례

### [facebookresearch/xformers](../../analyses/facebookresearch__xformers.md)

- 근거: [xformers/ops/fmha/dispatch.py · _dispatch_fw_priority_list / _run_priority_list](https://github.com/facebookresearch/xformers/blob/25217ff933c4d6d29dcc4e26d487ab8e1c327fc1/xformers/ops/fmha/dispatch.py), [xformers/ops/fmha/flash3.py · FwOp (not_supported_reasons)](https://github.com/facebookresearch/xformers/blob/25217ff933c4d6d29dcc4e26d487ab8e1c327fc1/xformers/ops/fmha/flash3.py)
- 학습에 쓰는 법: 학습 코드에 커널 여러 개를 두고 조건 검사 + 우선순위로 자동 선택, 탈락 사유를 남겨 진단
- 함정: 조용히 느린 백엔드로 떨어질 수 있음 — 선택된 백엔드를 로그로 확인

### [thu-ml/SageAttention](../../analyses/thu-ml__SageAttention.md)

- 근거: [sageattention/core.py · sageattn (arch 분기)](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/core.py)
- 학습에 쓰는 법: 장비별 최적 경로를 런타임 분기로

