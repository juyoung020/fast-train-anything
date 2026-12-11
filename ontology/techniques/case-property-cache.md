# 실행 행렬 케이스별 상태(반복 수·완료 여부 등)를 CaseCache 에 메모해 수천 케이스 상태 조회 시 파일 재파싱 방지 (`case-property-cache`)

- 분류: `postprocessing-reduction`
- 병목: `postprocessing-cost`
- 사용 저장소: 1개

## 사례

### [nasa/cape](../../analyses/nasa__cape.md)

- 근거: [cape/cfdx/cntl.py · CaseCache (get_value / save_value / clear_case)](https://github.com/nasa/cape/blob/cb833c9bdb2439c5e951454e5f7c10c979597521/cape/cfdx/cntl.py)
- 학습에 쓰는 법: 대규모 실험(하이퍼파라미터 스윕) 상태판은 실행별 상태를 캐시하고 변경 시에만 무효화
- 함정: 케이스가 다시 실행되면 clear_case 로 무효화 필요

