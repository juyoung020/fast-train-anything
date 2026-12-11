# 생성한 표를 msgpack+zlib로 디스크 캐시, 해상도 바뀌면 자동 재생성 (`versioned-table-cache`)

- 분류: `preprocessing-reduction`
- 병목: `preprocessing-cost`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [CoolProp/CoolProp](../../analyses/CoolProp__CoolProp.md)

- 근거: [Web/coolprop/Tabular.rst · HOME/.CoolProp/Tables, single_phase_logph.bin.z](https://github.com/CoolProp/CoolProp/blob/fde5289a2d1cdc1eebabc7f2837bcac6adda8f3c/Web/coolprop/Tabular.rst)
- 학습에 쓰는 법: 학습 시작 시 표 생성 비용을 캐시로 없애고 설정 해시로 무효화
- 함정: 디스크 캐시는 유체별 마지막 해상도만 보관 → 해상도를 번갈아 쓰면 매번 재생성

