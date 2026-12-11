# QP 헤시안의 패턴과 값을 to_bits 로 완전 비교해 같으면 Cholesky 분해를 재사용하고, 회전 전 역행렬은 호출 간 재사용이 확인된 뒤에만 캐시로 승격 (`bitwise-key-factor-reuse`)

- 분류: `warm-start-continuation`
- 병목: `algorithmic-complexity`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [dietmarwo/SQP-craft](../../analyses/dietmarwo__SQP-craft.md)

- 근거: [crates/activeset/src/lib.rs · Work::load (hessian_key, factor_reused, initial_j)](https://github.com/dietmarwo/SQP-craft/blob/912875425e277750b42ccba992d4561e8d4a0da2/crates/activeset/src/lib.rs)
- 효과: claim: qp-box 34.2x, qp-zero 13.3x, qp-free-dense 5.9x; source: docs/performance-30/RESULTS.md; conditions: 반복 헤시안 QP 배치
- 학습에 쓰는 법: 같은 행렬로 되풀이 풀이하는 경우(고정 질량행렬, 선형 MPC 의 헤시안)에는 입력 비트 키로 분해를 재사용하고, 키가 다르면 즉시 무효화한다.
- 함정: 근사 비교 대신 비트 비교를 써야 결과가 그대로 유지된다
- 함정: 역행렬 캐시는 재사용이 확인되기 전에는 만들지 않는다. 한 번 쓰고 버리는 경우의 비용을 피하기 위해서다

```
self.factor_reused = self.factor_valid
    && self.hessian_key.as_ref().is_some_and(|key| {
        key.pattern == h.pattern
            && key.values.len() == h.values.len()
            && key.values.iter().zip(&h.values)
                .all(|(a, b)| a.to_bits() == b.to_bits())
    });
if !self.factor_reused {
    // Invalidate before loading any changed or unverified Hessian.
```

