# 64B 배수로 정렬된 이진 텐서 청크(tenbin)로 저장해 디코딩 없이 mmap·RDMA 로 바로 사용 (`aligned-binary-tensor-format`)

- 분류: `preprocessing-reduction`
- 병목: `preprocessing-cost`, `serialization`
- 사용 저장소: 1개

## 사례

### [webdataset/webdataset](../../analyses/webdataset__webdataset.md)

- 근거: [src/webdataset/tenbin.py · 모듈 docstring (magic, length, bytes multiple of 64)](https://github.com/webdataset/webdataset/blob/e0953f9bba17b416d5792d5a263b171c266e78be/src/webdataset/tenbin.py)
- 학습에 쓰는 법: 관측·행동 배열은 pickle/JSON 대신 정렬된 원시 바이트로 저장해 로딩 시 디코딩 0

