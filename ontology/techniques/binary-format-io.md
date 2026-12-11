# 필드를 이진(tobytes)으로 쓰기, 압축 선택 (`binary-format-io`)

- 분류: `data-pipeline`
- 병목: `serialization`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [gerlero/foamlib](../../analyses/gerlero__foamlib.md)

- 근거: [src/foamlib/_files/_encoding.py · format_ == 'binary' → value.tobytes()](https://github.com/gerlero/foamlib/blob/7d082beaead1883a0be73e83a19f2b388add3d03/src/foamlib/_files/_encoding.py)
- 학습에 쓰는 법: 대량 시뮬 스냅숏은 ASCII 대신 이진으로 저장해 읽기/쓰기 비용을 줄인다.

