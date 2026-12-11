# KPLS(부분최소제곱)로 크리깅 하이퍼파라미터 차원 축소 (`kpls-reduced-kriging`)

- 분류: `model-reduction`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [jbussemaker/SBArchOpt](../../analyses/jbussemaker__SBArchOpt.md)

- 근거: [sb_arch_opt/algo/arch_sbo/models.py · ModelFactory.get_kriging_model / get_md_kriging_model (kpls_n_comp, 차원 부족 시 비활성)](https://github.com/jbussemaker/SBArchOpt/blob/b78705044ad45653e5e77d2f0e1dda67581d6096/sb_arch_opt/algo/arch_sbo/models.py)
- 학습에 쓰는 법: 고차원 HPO 에서 GP 학습 시간(우도 최적화 차원)을 줄인다.
- 함정: KPLS 는 계층 정보를 지원하지 않아 ignore_hierarchy=True, 범주형은 CONT_RELAX 로 바뀜

