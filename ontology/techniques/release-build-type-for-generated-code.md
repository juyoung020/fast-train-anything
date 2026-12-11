# 생성 C 코드를 Debug 대신 Release(Ninja+clang)로 빌드 (`release-build-type-for-generated-code`)

- 분류: `codegen`
- 병목: `developer-time`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [meco-group/CCTA-impact-2026](../../analyses/meco-group__CCTA-impact-2026.md)

- 근거: [impact_tutorial/design5.py · rockit.GlobalOptions.set_cmake_build_type('Release')](https://github.com/meco-group/CCTA-impact-2026/blob/415bf1aa33a5ad2141e480be68cc8b949379a965/impact_tutorial/design5.py), [impact_tutorial/README.md · Step 3: On the runtime statistics](https://github.com/meco-group/CCTA-impact-2026/blob/415bf1aa33a5ad2141e480be68cc8b949379a965/impact_tutorial/README.md)
- 학습에 쓰는 법: 코드 생성한 동역학·솔버를 학습 루프에 붙일 때 빌드 타입을 꼭 Release 로 확인한다.

```
rockit.GlobalOptions.set_cmake_flags(['-G','Ninja','-DCMAKE_C_COMPILER=clang','-DCMAKE_CXX_COMPILER=clang'])
rockit.GlobalOptions.set_cmake_build_type('Release')
```

