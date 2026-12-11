# 여러 획득함수를 다목적으로 두고 파레토에서 배치 제안 (`ensemble-acq-pareto-batch`)

- 분류: `multi-objective`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [jbussemaker/SBArchOpt](../../analyses/jbussemaker__SBArchOpt.md)

- 근거: [sb_arch_opt/algo/arch_sbo/infill.py · get_default_infill (EnsembleInfill([EI, LCB, PoI]), n_parallel) / SurrogateInfill.select_infill_solutions](https://github.com/jbussemaker/SBArchOpt/blob/b78705044ad45653e5e77d2f0e1dda67581d6096/sb_arch_opt/algo/arch_sbo/infill.py)
- 학습에 쓰는 법: 학습 실행 n 개를 동시에 돌릴 때 EI·LCB·PoI 파레토 해에서 n 개를 골라 탐색·활용을 섞는다.

