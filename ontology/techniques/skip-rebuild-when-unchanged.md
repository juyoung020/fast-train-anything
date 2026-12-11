# 메쉬 불변·위상 유지 스텝은 재구축 생략, 셋업 재사용 (`skip-rebuild-when-unchanged`)

- 분류: `warm-start-continuation`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [LuoXueling/MechFoundry](../../analyses/LuoXueling__MechFoundry.md)

- 근거: [src/warp_wrapper/core/shape_opt.py · 추정: shape-optimization fast paths (PR #4 설명)](https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/shape_opt.py)
- 효과: claim: 형상 최적화 236 → 89 s, 위상 최적화 239 → 92 s(다른 변경과 합산); source: https://github.com/LuoXueling/MechFoundry/pull/4; conditions: RTX A6000
- 학습에 쓰는 법: 설계 루프·커리큘럼에서 환경 기하가 안 바뀌면 메쉬·전처리기·적분점 캐시를 그대로 쓴다.

