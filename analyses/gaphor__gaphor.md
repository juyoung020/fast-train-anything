# gaphor/gaphor
A UML/SysML modeling desktop app. Unrelated to speedup, relevance none.
One general technique: a lazy cache of derived properties with version stamps (`gaphor/core/modeling/properties.py::derived.get/unioncache`). Because versions are global across properties, over-invalidation occurs.
Source: https://github.com/gaphor/gaphor/blob/73a61ff50d37201d329e1dbb96b18d2a621bde20/gaphor/core/modeling/properties.py
