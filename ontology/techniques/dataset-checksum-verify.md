# 데이터셋 내려받기 후 md5/sha256 체크섬으로 입력 동일성 검증 (`dataset-checksum-verify`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [mlcommons/training](../../analyses/mlcommons__training.md)

- 근거: [recommendation/verify_dataset.sh · 체크섬 파일 대조](https://github.com/mlcommons/training/blob/e309244f7f81ecb00da434cae98355a73fc50ff0/recommendation/verify_dataset.sh), [recommendation/md5sums_yambda_5b_processed.txt · md5 목록](https://github.com/mlcommons/training/blob/e309244f7f81ecb00da434cae98355a73fc50ff0/recommendation/md5sums_yambda_5b_processed.txt)
- 학습에 쓰는 법: 속도 비교 실험 전 입력 데이터·초기조건 파일이 같은지 해시로 확인

