# 대량 롤아웃 결과를 청크 단위로 압축 저장, 체크섬 매니페스트로 재개·복구 (`chunked-resumable-archive`)

- 분류: `data-pipeline`
- 병목: `correctness-risk`, `serialization`
- 사용 저장소: 1개

## 사례

### [GH-X-ST/Nausicaa](../../analyses/GH-X-ST__Nausicaa.md)

- 근거: [03_Control/03_Primitives/dense_archive_chunking.py · chunk status and repair helpers](https://github.com/GH-X-ST/Nausicaa/blob/78e75e8d1c710569ac5aff081053e34d57f5d45a/03_Control/03_Primitives/dense_archive_chunking.py), [03_Control/03_Primitives/dense_archive_runtime.py · chunked, resumable, compressed, worker-enabled, checksum-manifested](https://github.com/GH-X-ST/Nausicaa/blob/78e75e8d1c710569ac5aff081053e34d57f5d45a/03_Control/03_Primitives/dense_archive_runtime.py)
- 학습에 쓰는 법: 오프라인 데이터셋·평가 아카이브 생성이 몇 시간 걸릴 때 청크별 완료 표시와 해시로 중단 지점부터 재개.
- 함정: 청크 해시(file_sha256)로 손상·부분 쓰기 감지

