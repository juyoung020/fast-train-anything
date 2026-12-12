# 모든 면이 공유하는 전처리(모서리 샘플링·크기장·시딩 (`shared-prep-once-broadcast`)

- 분류: `preprocessing-reduction`
- 병목: `preprocessing-cost`, `serialization`
- 사용 저장소: 1개

다른 이름: 모든 면이 공유하는 전처리(모서리 샘플링·크기장·시딩, 전체 일의 절반)는 호출 스레드에서 한 번만 하고 결과를 워커에 전송. 큰 파일은 워커를 미리 띄워 파싱과 겹침

## 사례

### [CNCKitchen/meshStep](../../analyses/CNCKitchen__meshStep.md)

- 근거: [src/mesh/pool.ts · 모듈 주석 ("prep", TessPrep) / poolTuning.eagerChars=3_000_000 / run (this.spawn())](https://github.com/CNCKitchen/meshStep/blob/42d112de947e14dbcde1e1e86b66a6fbedb216ad/src/mesh/pool.ts)
- 학습에 쓰는 법: 환경 공통 자산(지형·맵 전처리)은 한 번 계산해서 방송하고, 워커별로 다시 계산하지 않는다.
- 함정: 각 워커가 STEP 텍스트를 직접 파싱한다. 파싱된 모델은 복사하지 않지만 메모리는 워커 수만큼 든다

