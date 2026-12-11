# 초안(학생) 학습에 필요한 타깃(교사) 은닉상태·출력을 오프라인으로 한 번 계산해 샤드+인덱스(mmap) 로 저장 — 학습 스텝에서 교사 forward 제거 (`precomputed-teacher-cache`)

- 분류: `preprocessing-reduction`
- 병목: `compute-bound`, `preprocessing-cost`
- 사용 저장소: 1개

## 사례

### [deepseek-ai/DeepSpec](../../analyses/deepseek-ai__DeepSpec.md)

- 근거: [deepspec/data/target_cache_dataset.py · pack_index_record, validate_target_cache_manifest](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/data/target_cache_dataset.py), [scripts/data/prepare_target_cache.py · prepare_target_cache](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/scripts/data/prepare_target_cache.py)
- 학습에 쓰는 법: 증류·초안 학습에서 교사가 고정이면 교사 출력을 캐시.
- 함정: 저장 용량이 매우 큼(약 38TB).

