# 할당 전에 필요 메모리를 배열 단위로 계산해 상한·기계 한도와 비교, 거부 메시지에 바꿀 것 제시 (`preflight-memory-budget`)

- 분류: `diagnose`
- 병목: `activation-memory`, `developer-time`, `memory-capacity`
- 사용 저장소: 5개

다른 이름: 설정(TP/PP/EP·GQA·SwiGLU·MoE)으로 가장 많이 실린 샤드의 파라미터·옵티마이저·활성 메모리를 이론 계산 / 실행 전 (이력 또는 모델 바이트 크기 x 시나리오 수)를 max_mem 과 비교해 초과 시 바로 예외 - track 축소나 풀 밖 실행을 안내 / 파라미터당 16바이트(bf16 2+기울기 2+fp32 마스터 4+Adam 8, fp32 누적 시 20), 활성 = L·s·b·h·(34+5·a·s/h)로 먼저 계산하고 병렬화 결정 / 풀이 전에 메모리와 fill 예산을 검사해 너무 큰 문제를 일찍 거절 / 할당 전에 필요 메모리를 배열 단위로 계산해 상한·기계 한도와 비교, 거부 메시지에 바꿀 것 제시

## 사례

### [alibaba/Pai-Megatron-Patch](../../analyses/alibaba__Pai-Megatron-Patch.md)

- 근거: [toolkits/auto_configurator/report_theoretical_memory.py · compute_weight_and_optimizer_memory](https://github.com/alibaba/Pai-Megatron-Patch/blob/a098ca5acbdeaf7172ce0393fa309b39a77506db/toolkits/auto_configurator/report_theoretical_memory.py)
- 학습에 쓰는 법: 병렬 설정을 실행 전에 걸러 OOM 시도·재시작 시간을 아낀다.
- 함정: 첫/마지막 PP 단계는 임베딩·출력층을 더 가짐 — 평균이 아닌 최대 샤드 기준으로

```
num_parameters_on_most_loaded_model_shard = (
    (num_parameters_in_transformer_layers / args.pipeline_model_parallel_size) + embedding_size
) / args.tensor_model_parallel_size
```

### [dietmarwo/SQP-craft](../../analyses/dietmarwo__SQP-craft.md)

- 근거: [crates/sqp/src/partitioned.rs · sparse::Symbolic::of(&pattern, budget) / sparse::kkt_fill](https://github.com/dietmarwo/SQP-craft/blob/912875425e277750b42ccba992d4561e8d4a0da2/crates/sqp/src/partitioned.rs)
- 학습에 쓰는 법: 대형 배치나 모델을 실행하기 전에 메모리를 미리 계산해, 중간에 OOM 이 나지 않게 한다.

### [nasa/fmdtools](../../analyses/nasa__fmdtools.md)

- 근거: [src/fmdtools/sim/propagate.py · MultiSimulation.check_hist_memory / check_mdl_memory](https://github.com/nasa/fmdtools/blob/ffe664030e724d3cf5f7da6effb9c3659e2a9b49/src/fmdtools/sim/propagate.py)
- 학습에 쓰는 법: 대량 병렬 롤아웃·리플레이 버퍼 할당 전 총 바이트를 계산해 OOM 전에 실패시키기
- 함정: get_memory 추정치 기반이라 파이썬 객체 오버헤드는 과소추정 가능(추정)

```
tot_mem = int(mem_total) * int(nscens)
if tot_mem > self.max_mem:
    raise Exception("Mdlhist has size: " ...
```

### [ref/huggingface](../../analyses/ref__huggingface.md)

- 근거: [https://nanotron-ultrascale-playbook.static.hf.space/index.html · Memory usage in Transformers](https://github.com/ref/huggingface/blob/0000000000000000000000000000000000000000/https://nanotron-ultrascale-playbook.static.hf.space/index.html)
- 효과: claim: 선택 재계산으로 GPT-3 175B 활성 70%↓, 계산 2.7%↑; 전체 재계산은 30-40%↑; source: https://nanotron-ultrascale-playbook.static.hf.space/index.html; conditions: ''
- 학습에 쓰는 법: mbs 최대→DP→기울기 누적 순으로 전역 배치 맞추기.
- 함정: TP 를 노드 밖(8→16)으로 내면 ~43% 저하, PP 는 ~14%
- 함정: DP 512 넘으면 통신을 다 못 숨김

### [tangency-labs/fieldcraft](../../analyses/tangency-labs__fieldcraft.md)

- 근거: [crates/lbm/src/memory.rs · POPULATIONS / HEAT / FRAME ... per-cell byte constants](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/crates/lbm/src/memory.rs), [docs/manual/structural/linear-solvers.md · factor's size is computed and checked against a cap before any of its memory is committed](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/docs/manual/structural/linear-solvers.md)
- 학습에 쓰는 법: 환경 수·지평선·버퍼 크기로 GPU 메모리를 미리 계산해 OOM 대신 즉시 '환경 수를 N 이하로' 메시지를 낸다.
- 함정: 장애물 링크처럼 표면에 의존하는 항은 셈에서 빠져 약간 더 쓴다(테스트가 여유를 명시).

