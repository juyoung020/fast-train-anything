# mattpocock/skills (relevance: none)

- 에이전트용 엔지니어링 스킬 약 40개를 모은 저장소다(진단, TDD, 리뷰, 스펙 작성, 티켓 쪼개기 등). 수치 코드는 없다.
- 참고할 점은 `skills/engineering/diagnosing-bugs/SKILL.md` 의 1단계 하나다. 원인을 추측하기 전에, 증상을 정확히 잡아내는 빠르고(초 단위) 결정적인(시각·시드 고정) 명령 하나부터 만든다. 성능 회귀는 기준선을 먼저 재고 이분 탐색으로 찾는다("Measure first, fix second").
- 학습에 쓰는 법: training-fast-anything 스킬도 같은 순서를 따른다. 먼저 고정 시드 스텝 벤치와 정답 대조 명령을 만들고 그다음 최적화한다. 단계마다 완료 조건 체크리스트를 두는 형식도 가져다 쓸 수 있다.
- 출처: https://github.com/mattpocock/skills/blob/26fa27ad68141638ee4bc87a99b37dbca79a13da/skills/engineering/diagnosing-bugs/SKILL.md
