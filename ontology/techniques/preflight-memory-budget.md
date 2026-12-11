# 할당 전에 필요 메모리를 배열 단위로 계산해 상한·기계 한도와 비교, 거부 메시지에 바꿀 것 제시 (`preflight-memory-budget`)

- 분류: `memory-layout`
- 병목: `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [tangency-labs/fieldcraft](../../analyses/tangency-labs__fieldcraft.md)

- 근거: [crates/lbm/src/memory.rs · POPULATIONS / HEAT / FRAME ... per-cell byte constants](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/crates/lbm/src/memory.rs), [docs/manual/structural/linear-solvers.md · factor's size is computed and checked against a cap before any of its memory is committed](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/docs/manual/structural/linear-solvers.md)
- 학습에 쓰는 법: 환경 수·지평선·버퍼 크기로 GPU 메모리를 미리 계산해 OOM 대신 즉시 '환경 수를 N 이하로' 메시지를 낸다.
- 함정: 장애물 링크처럼 표면에 의존하는 항은 셈에서 빠져 약간 더 쓴다(테스트가 여유를 명시).

