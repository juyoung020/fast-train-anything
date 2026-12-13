# hakimel/reveal.js (relevance: none)
An HTML presentation slide framework (TypeScript/JS + SCSS). Unrelated to speeding up training or simulation computation.
There is one point to note. Only slides within `viewDistance` (`mobileViewDistance` on mobile) of the current slide lazily load `data-src` media and iframes, and unload them when out of range (`js/controllers/slidecontent.js` load/unload, `js/config.ts` preloadIframes).
No speed claims, and tests use QUnit.
Source: https://github.com/hakimel/reveal.js/blob/e240e175232fa2de660a02bc0d7bf5f655b159bb/js/controllers/slidecontent.js
