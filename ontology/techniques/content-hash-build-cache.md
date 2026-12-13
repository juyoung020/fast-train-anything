# Cache build artifacts (.tar.zst+meta) per Turbo task hash (16 hex digits), ported and restored in CI (`content-hash-build-cache`)

- Category: `data-pipeline`
- Bottleneck: `developer-time`, `wallclock-eval-cost`
- Repositories: 2

Also known as: Build keys from input content hash (+type/attributes); skip rebuild if artifacts are complete / Port and restore in CI a build-artifact (.tar.zst+meta) cache keyed by the Turbo task hash (16-digit hex)

## Cases

### [DroneDB/DroneDB](../../analyses/DroneDB__DroneDB.md)

- Evidence: [src/library/build.cpp · buildKeyOfRow / getBuildStatus / isTargetBuildComplete](https://github.com/DroneDB/DroneDB/blob/9bfa876a0c234cd95eb6dbffebabfb027f6e21d3/src/library/build.cpp)
- Use in training: Manage dataset preprocessing, observation tables and generated kernel caches with input-hash keys so only changed items are rebuilt
- Pitfalls: Sidecar files (.prj, .dbf) need dependency rules that trigger primary file rebuilds (code comment warns of a bug where orphan sidecars rebuild forever as incomplete)

```
std::string buildKeyOfRow(const std::string& hash, EntryType type, const json& properties) {
    e.hash = hash; ... return entryHandler(type).buildKey(e); }
status.complete = target && isTargetBuildComplete(buildDirectory, *target);
```

### [morluto/rea](../../analyses/morluto__rea.md)

- Evidence: [scripts/ci/portable-build-cache.mjs · readTasks / copyEntry](https://github.com/morluto/rea/blob/6c8c76ac9b8afa1808a40ac66259c5397a029602/scripts/ci/portable-build-cache.mjs)
- Use in training: Port training preprocessing and kernel-compilation artifacts across CI and machines keyed by an input hash to avoid rebuilds
- Pitfalls: A cache eviction during the build can make hit entries disappear, so ENOENT must be tolerated (code comment)

