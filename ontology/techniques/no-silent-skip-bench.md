# 필요한 장치가 없거나 설정 실패 시 벤치·테스트가 통과로 둔갑하지 않게 (`no-silent-skip-bench`)

- 분류: `verification`
- 병목: `measurement-error`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [tangency-labs/fieldcraft](../../analyses/tangency-labs__fieldcraft.md)

- 근거: [crates/lbm-gpu/tests/throughput.rs · admit_gpu](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/crates/lbm-gpu/tests/throughput.rs)
- 학습에 쓰는 법: GPU 학습 벤치·CI에서 CUDA 미검출 시 CPU로 조용히 돌아 통과하는 일을 막는다.
- 함정: 오류 문구('no GPU device')만으로 건너뛰기를 허용하면 안 된다(테스트가 명시).

```
/// A required device or a failed setup must never turn a benchmark into a passing no-op.
Err(Error::NoDevice) if !required => Ok(None),
Err(error) => Err(error),
```

