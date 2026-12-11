# 입력 콘텐츠 해시(+타입·속성)로 빌드 키를 만들어 산출물이 완전하면 재빌드 생략 (`content-hash-build-cache`)

- 분류: `data-pipeline`
- 병목: `developer-time`, `wallclock-eval-cost`
- 사용 저장소: 2개

다른 이름: Turbo 작업 해시(16자리 hex)별 빌드 산출물(.tar.zst+meta) 캐시를 CI에서 이식·복원 / 입력 콘텐츠 해시(+타입·속성)로 빌드 키를 만들어 산출물이 완전하면 재빌드 생략

## 사례

### [DroneDB/DroneDB](../../analyses/DroneDB__DroneDB.md)

- 근거: [src/library/build.cpp · buildKeyOfRow / getBuildStatus / isTargetBuildComplete](https://github.com/DroneDB/DroneDB/blob/9bfa876a0c234cd95eb6dbffebabfb027f6e21d3/src/library/build.cpp)
- 학습에 쓰는 법: 데이터셋 전처리·관측 테이블·생성 커널 캐시를 입력 해시 키로 관리해 바뀐 것만 다시 만든다
- 함정: 사이드카 파일(.prj, .dbf)은 주 파일 재빌드를 유발하는 의존성 규칙이 필요(고아 사이드카는 영원히 미완성으로 재빌드되는 버그를 코드 주석이 경고)

```
std::string buildKeyOfRow(const std::string& hash, EntryType type, const json& properties) {
    e.hash = hash; ... return entryHandler(type).buildKey(e); }
status.complete = target && isTargetBuildComplete(buildDirectory, *target);
```

### [morluto/rea](../../analyses/morluto__rea.md)

- 근거: [scripts/ci/portable-build-cache.mjs · readTasks / copyEntry](https://github.com/morluto/rea/blob/6c8c76ac9b8afa1808a40ac66259c5397a029602/scripts/ci/portable-build-cache.mjs)
- 학습에 쓰는 법: 학습 전처리·커널 컴파일 산출물을 입력 해시 키로 CI·장비 간 이식해 재빌드를 피한다
- 함정: 빌드 도중 캐시 축출로 적중 항목이 사라질 수 있어 ENOENT를 허용해야 한다(코드 주석)

