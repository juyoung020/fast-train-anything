# hakimel/reveal.js (relevance: none)
HTML 발표 슬라이드 프레임워크(TypeScript/JS + SCSS). 학습·시뮬 계산 고속화와 무관하다.
참고할 점은 하나다. 현재 슬라이드에서 `viewDistance`(모바일은 `mobileViewDistance`) 안에 있는 슬라이드만 `data-src` 미디어·iframe 을 지연 로드하고, 범위를 벗어나면 내린다(`js/controllers/slidecontent.js` load/unload, `js/config.ts` preloadIframes).
속도 주장은 없고, 테스트는 QUnit 이다.
출처: https://github.com/hakimel/reveal.js/blob/e240e175232fa2de660a02bc0d7bf5f655b159bb/js/controllers/slidecontent.js
