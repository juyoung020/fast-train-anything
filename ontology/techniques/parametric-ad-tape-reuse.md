# CppAD 동적 파라미터(new_dynamic)로 암시적 RK 스테이지 AD 테이프를 스텝 간 캐시하고 분기 변화 시 자동 재녹화 (`parametric-ad-tape-reuse`)

- 분류: `differentiation`
- 병목: `recompilation`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [onurtuncer/Aetherion](../../analyses/onurtuncer__Aetherion.md)

- 근거: [Aetherion/ODE/RKMK/Core/TapeParameters.h · TapeParameter](https://github.com/onurtuncer/Aetherion/blob/50611b6fa2c8e54343a89fd62c512cf1867628ee/Aetherion/ODE/RKMK/Core/TapeParameters.h), [Aetherion/ODE/RKMK/Core/Newton.h · forward_or_retape](https://github.com/onurtuncer/Aetherion/blob/50611b6fa2c8e54343a89fd62c512cf1867628ee/Aetherion/ODE/RKMK/Core/Newton.h), [Aetherion/ODE/RKMK/Integrators/RadauIIA_RKMK_ProductSE3.h · RadauIIA_RKMK_ProductSE3::step](https://github.com/onurtuncer/Aetherion/blob/50611b6fa2c8e54343a89fd62c512cf1867628ee/Aetherion/ODE/RKMK/Integrators/RadauIIA_RKMK_ProductSE3.h)
- 학습에 쓰는 법: 암시적 물리 적분기나 미분 가능 시뮬레이터에서 매 스텝 연산 그래프(AD 테이프)를 다시 녹화하지 않고 시작 상태·시간·제어 입력만 동적 파라미터로 주입해 야코비안 비용을 크게 줄인다.
- 함정: 구(stale) 테이프가 새 영역에서 정의되지 않은 연산(예: sqrt 음수)을 실행할 때 CppAD NaN 검사가 compare_change_number 확인 전에 중단시켜 버리므로, 첫 0차 평가에서 check_for_nan을 잠시 끄고 분기 변화 여부를 먼저 확인해야 함
- 함정: 캐시된 테이프는 스레드 안전하지 않으므로 병렬 롤아웃에서는 워커마다 별도 적분기 인스턴스를 두어야 함

```
tape.check_for_nan(false);
std::vector<double> yd = tape.Forward(0, xd);
tape.check_for_nan(check);
if (tape.compare_change_number() > 0) {
    tape = std::forward<BuildTape>(build)(xd);
    ++retapes;
    return tape.Forward(0, xd);
}
```

