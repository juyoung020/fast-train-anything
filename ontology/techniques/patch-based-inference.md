# 메모리 많이 쓰는 앞 단계를 공간 패치 단위로 실행(수용 영역만큼 겹쳐 재계산) (`patch-based-inference`)

- 분류: `memory-saving`
- 병목: `activation-memory`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [mit-han-lab/tinyengine](../../analyses/mit-han-lab__tinyengine.md)

- 근거: [code_generator/PatchBasedUtil.py · getPatchParams / get_recompute_layer](https://github.com/mit-han-lab/tinyengine/blob/47bb283ce9d7e33c6fea623b3792726046dc9cfa/code_generator/PatchBasedUtil.py)
- 효과: claim: MobileNetV2 피크 메모리 8배 감소; source: README.md; conditions: patch-based 단계를 분할 지점(split_idx)까지 적용
- 학습에 쓰는 법: 고해상도 관측 인코더 앞단 활성 메모리가 병목이면 공간 타일 단위로 끝까지 흘려보낸다
- 함정: 패치 경계의 수용 영역 겹침만큼 계산이 중복됨 — 분할 지점·패치 수를 피크 메모리와 계산량으로 함께 고름

```
grain_size = out_shape // n_patch
patch_params["single_rf"] = compute_receptive_field(layers, patch_params["layer_cnt"], 1)
patch_params["grain_rf"] = compute_receptive_field(layers, patch_params["layer_cnt"], grain_size)
patch_params["pad_l"] = patch_params["single_rf"] // 2
```

