# InternLM/xtuner

## 개요
v1 엔진은 대형 MoE 학습·RL 용. FSDP2 + EP(DeepEP), 층 안 마이크로배치 겹침, FP8 미세 단위 스케일 grouped GEMM, 동기 없는 청크 손실.

## 속도 주장
이 커밋에서 정량 주장을 확인하지 못함(speed_claims 비움).

## 기법
- **domino EP** — 한 층 호출에 마이크로배치 여럿, 단계별 교차 실행으로 dispatch/combine 통신을 다른 배치의 전문가 계산 뒤에 숨김. 순·역방향 EventOverlap 짝 전달. [moe_decoder_layer.py](https://github.com/InternLM/xtuner/blob/81d29f6eba845158c16f8219a8e3777d07ea1bcc/xtuner/v1/module/decoder_layer/moe_decoder_layer.py), [deepep.py](https://github.com/InternLM/xtuner/blob/81d29f6eba845158c16f8219a8e3777d07ea1bcc/xtuner/v1/module/dispatcher/deepep.py)
- **FP8 타일/블록 grouped GEMM** — 가중치 128×128 블록, 활성 1×128 타일, 전문가별 128 배수 확장 전치 양자화, amax 는 fp64 로 스케일 계산. [float8_gmm_tile_wise.py](https://github.com/InternLM/xtuner/blob/81d29f6eba845158c16f8219a8e3777d07ea1bcc/xtuner/v1/float8/float8_gmm_tile_wise.py)
- **FSDP FP8 스케일 일괄 사전계산** — 같은 모양 가중치를 쌓아 한 번에, 블록이 샤드 경계를 가르면 amax MAX all-reduce. [fsdp_utils.py](https://github.com/InternLM/xtuner/blob/81d29f6eba845158c16f8219a8e3777d07ea1bcc/xtuner/v1/float8/fsdp_utils.py)
- **동기 없는 청크 손실** — 누적 스칼라를 GPU 에서 생성, 청크마다 즉시 grad. [chunk_loss.py](https://github.com/InternLM/xtuner/blob/81d29f6eba845158c16f8219a8e3777d07ea1bcc/xtuner/v1/loss/chunk_loss.py)

## 검증
ci/config 에 MoE 학습 설정, tests 디렉터리에 정확성 테스트. 성능 벤치는 확인 못함.

## 반면교사
- CPU 스칼라를 CUDA 로 복사하면 청크 루프 앞에서 호스트가 멈춤(코드 주석이 직접 경고).
- 비 pinned 동기 복사가 TODO 로 남아 있음.

## 출처
- https://github.com/InternLM/xtuner/blob/81d29f6eba845158c16f8219a8e3777d07ea1bcc/xtuner/v1/module/decoder_layer/moe_decoder_layer.py
- https://github.com/InternLM/xtuner/blob/81d29f6eba845158c16f8219a8e3777d07ea1bcc/xtuner/v1/module/dispatcher/deepep.py
- https://github.com/InternLM/xtuner/blob/81d29f6eba845158c16f8219a8e3777d07ea1bcc/xtuner/v1/float8/float8_gmm_tile_wise.py
- https://github.com/InternLM/xtuner/blob/81d29f6eba845158c16f8219a8e3777d07ea1bcc/xtuner/v1/float8/fsdp_utils.py
- https://github.com/InternLM/xtuner/blob/81d29f6eba845158c16f8219a8e3777d07ea1bcc/xtuner/v1/loss/chunk_loss.py
