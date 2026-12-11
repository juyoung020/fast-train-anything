# 컴파일 타임 차원 N을 템플릿으로 고정한 스택 상주 Eigen 고정 크기 뉴턴 루프(제로 힙 할당) (`compile-time-fixed-eigen-newton`)

- 분류: `memory-layout`
- 병목: `latency-bound`, `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [onurtuncer/Aetherion](../../analyses/onurtuncer__Aetherion.md)

- 근거: [Aetherion/ODE/RKMK/Core/Newton.h · NewtonSolve](https://github.com/onurtuncer/Aetherion/blob/50611b6fa2c8e54343a89fd62c512cf1867628ee/Aetherion/ODE/RKMK/Core/Newton.h), [Aetherion/ODE/RKMK/Core/StageResidualIRKProductSE3.h · StageResidualIRK_ProductSE3](https://github.com/onurtuncer/Aetherion/blob/50611b6fa2c8e54343a89fd62c512cf1867628ee/Aetherion/ODE/RKMK/Core/StageResidualIRKProductSE3.h)
- 학습에 쓰는 법: 소형 고정 차원 물리·필터·트림 솔버에서 동적 할당과 포인터 간접 참조를 제거해 캐시 지역성과 SIMD 벡터화를 높인다.
- 함정: RadauIIA_RKMK_ProductSE3::step에서는 sol을 동적 Eigen::VectorXd로 생성해 고정 크기 오버로드 대신 동적 경로를 타는 구간이 있음
- 함정: CppAD Forward/Jacobian API 자체가 std::vector를 반환하므로 AD 호출 경계 힙 트래픽은 별도 남음

```
using VecN = Eigen::Matrix<double, N, 1>;
using MatN = Eigen::Matrix<double, N, N>;
return detail::newton_loop<VecN, MatN>(std::forward<Eval>(eval), x, opt, [](int) { return VecN{}; });
```

