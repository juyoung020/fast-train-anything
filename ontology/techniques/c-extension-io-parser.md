# 큰 CSV·삼각망(.tri) 파일 읽기를 C 확장으로 - 행 수를 먼저 세어 NumPy 배열을 한 번에 할당하고 열별로 채움 (`c-extension-io-parser`)

- 분류: `postprocessing-reduction`
- 병목: `postprocessing-cost`, `python-overhead`
- 사용 저장소: 1개

## 사례

### [nasa/cape](../../analyses/nasa__cape.md)

- 근거: [src/capec_CSVFile.c · capec_CSVFileCountLines / capeCSV_ReadFLOAT32](https://github.com/nasa/cape/blob/cb833c9bdb2439c5e951454e5f7c10c979597521/src/capec_CSVFile.c), [src/_capemodule.c · _cape 확장 모듈](https://github.com/nasa/cape/blob/cb833c9bdb2439c5e951454e5f7c10c979597521/src/_capemodule.c), [src/capec_Tri.c · 삼각망 읽기](https://github.com/nasa/cape/blob/cb833c9bdb2439c5e951454e5f7c10c979597521/src/capec_Tri.c)
- 학습에 쓰는 법: 학습 로그·데이터셋 파싱처럼 반복되는 대용량 텍스트 후처리는 행 수 사전 계수 + 사전 할당 네이티브 파서로
- 함정: C 확장이 없으면 파이썬 경로로 폴백(추정 - 일반적 구성)

```
// Count data lines in open file
size_t capec_CSVFileCountLines(FILE *fp)
int capeCSV_ReadFLOAT32(FILE *fp, float *coldata, size_t irow)
```

