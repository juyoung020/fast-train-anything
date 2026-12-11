# deepspeedai/DeepSpeed — ZeRO·오프로드·CPU SIMD Adam

## 개요
ZeRO 메모리 샤딩의 원조. 학습 고속화 관점의 핵심은 (1) ZeRO 1/2/3, (2) ZeRO-3 실행 추적 프리페치, (3) CPU 오프로드용 SIMD Adam, (4) multi-tensor-apply 융합 옵티마이저. README에는 벤치 수치 대신 논문·블로그 링크만 있어 speed_claims 비움.

## 기법
### 1. ZeRO (`deepspeed/runtime/zero/stage_1_and_2.py`, `stage3.py`)
1단계 옵티마이저 상태, 2단계 +기울기, 3단계 +파라미터 샤딩. 연속 기울기 버퍼(`contiguous_gradients`), IPG 버킷(`reduce_bucket_size=5e8`), `overlap_comm`(기본 꺼짐).
### 2. 추적 기반 프리페치 (`partitioned_param_coordinator.py`)
첫 스텝 RECORD → 서브모듈 순서 저장 → 이후 순서대로 `prefetch_bucket_sz` 만큼 미리 all-gather, `max_reuse_distance_in_numel` 안이면 해제 보류. 순서가 다르면 INVALID.
### 3. CPU SIMD Adam (`csrc/includes/simd.h`, `cpu_adam.h`)
매크로로 ISA 추상화(AVX512 `_mm512_fmadd_ps`, NEON, SVE, RVV). `Step_8 → Step_4 → Step_1` 로 span 언롤 폭을 줄여 꼬리 처리. 128M 원소 TILE마다 OpenMP. 갱신 직후 BF16 사본을 같은 루프에서 기록(`set_params_copy`). BF16 변환은 정수 연산으로 round-to-nearest-even + NaN 처리.
```cpp
simd_fma<span>(momentum_4, grad_4, betta1_minus1_4, momentum_4);
simd_sqrt<span>(grad_4, variance_4);
simd_fma<span>(grad_4, grad_4, bias2_sqrt, eps_4);
simd_div<span>(grad_4, momentum_4, grad_4);
```
### 4. multi-tensor-apply (`csrc/adam/multi_tensor_apply.cuh`)
텐서 주소 목록을 커널 인자에 넣어 런치 1회. 깊이별 최대 텐서 수 {110,64,48,36,30}, 블록 320.

## 검증·측정
tests/unit 의 분산 단위 테스트. 공개 벤치 수치 없음.

## 반면교사
`overlap_comm=False` 기본값 — 켜지 않으면 통신이 역전파 뒤에 직렬로 붙는다.

## 학습에 쓰는 법
CPU 쪽 옵티마이저·전처리를 만들 때 simd.h 매크로 + span 언롤 + OpenMP 타일 구조를 그대로 본뜬다. ARM 보드에서는 NEON/SVE 경로.

## 출처
- https://github.com/deepspeedai/DeepSpeed/blob/6f3c014ccf6c627cd5df7e959a13aeaccbc5e833/csrc/includes/simd.h
- https://github.com/deepspeedai/DeepSpeed/blob/6f3c014ccf6c627cd5df7e959a13aeaccbc5e833/csrc/includes/cpu_adam.h
- https://github.com/deepspeedai/DeepSpeed/blob/6f3c014ccf6c627cd5df7e959a13aeaccbc5e833/csrc/adam/cpu_adam_impl.cpp
- https://github.com/deepspeedai/DeepSpeed/blob/6f3c014ccf6c627cd5df7e959a13aeaccbc5e833/csrc/adam/multi_tensor_apply.cuh
- https://github.com/deepspeedai/DeepSpeed/blob/6f3c014ccf6c627cd5df7e959a13aeaccbc5e833/deepspeed/runtime/zero/partitioned_param_coordinator.py
- https://github.com/deepspeedai/DeepSpeed/blob/6f3c014ccf6c627cd5df7e959a13aeaccbc5e833/deepspeed/runtime/zero/stage_1_and_2.py
