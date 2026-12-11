# 결과 정리를 clean(재시작 파일 등 일부) / archive(그룹·폴더 tar 후 원본 삭제) / skeleton(최소만 남김) 단계로 나눈 보관 정책 (`tiered-result-archiving`)

- 분류: `postprocessing-reduction`
- 병목: `memory-capacity`, `postprocessing-cost`
- 사용 저장소: 1개

## 사례

### [nasa/cape](../../analyses/nasa__cape.md)

- 근거: [cape/cfdx/archivist.py · CaseArchivist.clean / archive / skeleton / _archive_tar_groups](https://github.com/nasa/cape/blob/cb833c9bdb2439c5e951454e5f7c10c979597521/cape/cfdx/archivist.py), [cape/cfdx/tarcmd.py · tar / untar](https://github.com/nasa/cape/blob/cb833c9bdb2439c5e951454e5f7c10c979597521/cape/cfdx/tarcmd.py)
- 학습에 쓰는 법: 체크포인트·롤아웃 기록 보관을 단계별 정책(최근만 원본, 나머지 묶음·최소화)으로 디스크 사용 제한
- 함정: SAFETY_LEVELS 로 삭제 위험도를 구분

