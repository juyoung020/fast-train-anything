# gaphor/gaphor
UML·SysML 모델링 데스크톱 앱. 고속화와 무관, 관련도 none.
일반 기법 하나: 파생 속성 버전 스탬프 지연 캐시(`gaphor/core/modeling/properties.py::derived.get/unioncache`). 버전이 속성 전역이라 과무효화가 생긴다.
출처: https://github.com/gaphor/gaphor/blob/73a61ff50d37201d329e1dbb96b18d2a621bde20/gaphor/core/modeling/properties.py
