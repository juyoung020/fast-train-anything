# 지형 쿼드트리 타일 메시·충돌체를 AsyncComputeTaskPool 에서 생성, DashMap 캐시 (`async-tile-generation-cache`)

- 분류: `async-pipelining`
- 병목: `tail-latency`
- 사용 저장소: 1개

## 사례

### [wesfly/kestrel](../../analyses/wesfly__kestrel.md)

- 근거: [src/scenery/terrain.rs · TileCache (Arc<DashMap>) / Task<Option<(Mesh, Collider)>>](https://github.com/wesfly/kestrel/blob/86cba907d341b50336ea6e04e205edf29f24d021/src/scenery/terrain.rs)
- 학습에 쓰는 법: 환경 자산(지형·장애물) 생성을 메인 스텝 루프 밖 비동기 작업으로 빼고 캐시해 스텝 지연 튐을 없앤다.

