# brendangregg/FlameGraph

## 개요
샘플 스택을 "folded"(`f1;f2;f3 count`) 형식으로 접고(`stackcollapse-*.pl`) SVG로 그리는(`flamegraph.pl`) 도구. 사실상 업계 표준 교환 형식.

## 기법
- `folded-stack-aggregation`: 이름 정렬 병합, `--minwidth`로 작은 프레임 생략, `--flamechart`는 시간순·비병합, `--inverted` 아이시클, stackcollapse-perf `--inline`(addr2line), `--kernel`·`--jit` 주석.
- `differential-flamegraph`: `difffolded.pl -n before after | flamegraph.pl` — 폭은 after, 색은 증가(빨강)/감소(파랑). 반대 방향(`--negate`)도 같이 그려 사라진 스택 확인.

## 검증
test.sh가 test/ perf 샘플 → test/results 기대 출력 비교.

## 반면교사
x축을 시간으로 오독. 프레임 포인터 없는 빌드의 끊긴 스택.

## 출처
- https://github.com/brendangregg/FlameGraph/blob/41fee1f99f9276008b7cd112fca19dc3ea84ac32/flamegraph.pl
- https://github.com/brendangregg/FlameGraph/blob/41fee1f99f9276008b7cd112fca19dc3ea84ac32/difffolded.pl
- https://github.com/brendangregg/FlameGraph/blob/41fee1f99f9276008b7cd112fca19dc3ea84ac32/stackcollapse-perf.pl
