# quarto-dev/quarto-cli

## 개요
Pandoc 기반 문서 출판 CLI. 실행 계산은 외부 엔진 몫이라 관련도 partial — 재계산 회피 캐시와 무비용 계측이 쓸 만하다.

## 속도 주장
없음.

## 기법
1. **내용 해시 동결** (`src/command/render/freeze.ts::freezeExecuteResult/defrostExecuteResult`, `src/core/sass/cache.ts::SassCache`, `src/core/jupyter/filtered-notebook-cache.ts`): 입력 해시가 같으면 재실행 생략, LF 정규화 후 md5.
2. **꺼짐 시 오버헤드 0 계측** (`src/core/performance/function-times.ts::makeTimedFunction`): 환경변수 없으면 원 함수 반환. 캐시 적중 카운터, Perfetto 변환.

## 검증·측정
함수별 Stats·캐시 카운터. 벤치 수치 없음.

## 반면교사
동결 해시가 입력 파일 내용만 봄(추정: 외부 데이터 변경을 놓침).

## 출처
- https://github.com/quarto-dev/quarto-cli/blob/3884a5a2af5e4e485c86ae6536ea93ac3cd06246/src/command/render/freeze.ts
- https://github.com/quarto-dev/quarto-cli/blob/3884a5a2af5e4e485c86ae6536ea93ac3cd06246/src/core/sass/cache.ts
- https://github.com/quarto-dev/quarto-cli/blob/3884a5a2af5e4e485c86ae6536ea93ac3cd06246/src/core/jupyter/filtered-notebook-cache.ts
- https://github.com/quarto-dev/quarto-cli/blob/3884a5a2af5e4e485c86ae6536ea93ac3cd06246/src/core/performance/function-times.ts
- https://github.com/quarto-dev/quarto-cli/blob/3884a5a2af5e4e485c86ae6536ea93ac3cd06246/src/core/performance/perfetto-utils.ts
