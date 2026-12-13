# Cache derived property values on the object keyed by (owner, data, version); bump a global property version on sub-property change, recompute on mismatch (`version-stamped-derived-cache`)

- Category: `postprocessing-reduction`
- Bottleneck: `algorithmic-complexity`, `python-overhead`
- Repositories: 1

Also known as: Attach derived property values to objects as an (owner, data, version) cache; when a subproperty changes, bump only the property's global version and recompute on next lookup if versions mismatch - no per-object invalidation traversal

## Cases

### [gaphor/gaphor](../../analyses/gaphor__gaphor.md)

- Evidence: [gaphor/core/modeling/properties.py · unioncache / derived.get / derived._update (self.version += 1)](https://github.com/gaphor/gaphor/blob/73a61ff50d37201d329e1dbb96b18d2a621bde20/gaphor/core/modeling/properties.py)
- Use in training: Lazily invalidate rarely changing source-derived values such as normalization stats or derived observations with a global version counter
- Pitfalls: Version is global per property, so one object's change invalidates every object's cache (over-invalidation)
- Pitfalls: Without subsets, recompute every time with no cache

```
uc = getattr(obj, self._name)
if uc.version != self.version:
    uc = self._update(obj)
```

