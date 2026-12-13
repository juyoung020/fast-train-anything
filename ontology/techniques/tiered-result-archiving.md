# Tiered retention: clean (some files like restarts) / archive (tar groups or folders, delete originals) / skeleton (keep minimum) (`tiered-result-archiving`)

- Category: `postprocessing-reduction`
- Bottleneck: `memory-capacity`, `postprocessing-cost`
- Repositories: 1

Also known as: An archival policy that splits result cleanup into clean (some, like restart files) / archive (tar a group or folder then delete the original) / skeleton (keep only the minimum) stages

## Cases

### [nasa/cape](../../analyses/nasa__cape.md)

- Evidence: [cape/cfdx/archivist.py · CaseArchivist.clean / archive / skeleton / _archive_tar_groups](https://github.com/nasa/cape/blob/cb833c9bdb2439c5e951454e5f7c10c979597521/cape/cfdx/archivist.py), [cape/cfdx/tarcmd.py · tar / untar](https://github.com/nasa/cape/blob/cb833c9bdb2439c5e951454e5f7c10c979597521/cape/cfdx/tarcmd.py)
- Use in training: Limit disk use of checkpoint and rollout-record retention by a per-stage policy (originals only for recent ones, the rest bundled or minimized)
- Pitfalls: Deletion risk is graded with SAFETY_LEVELS

