# 데이터마다 소유 스레드 1개, 다른 스레드는 불변 스냅샷만 읽고 명령은 큐로 (`single-writer-snapshot-threads`)

- 분류: `cpu-parallel`
- 병목: `host-sync`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [Xarin94/Corv-GCS](../../analyses/Xarin94__Corv-GCS.md)

- 근거: [docs/IMPLEMENTATION.md · Lo stato si legge, non si interroga / I comandi vanno in coda](https://github.com/Xarin94/Corv-GCS/blob/4532a304e8480df1e09f2ce5622dcad52f285a61/docs/IMPLEMENTATION.md)
- 학습에 쓰는 법: 비동기 수집(액터·러너·학습기)에서 공유 상태 잠금 대신 소유 스레드 + 스냅샷 발행으로 경합을 없앤다

