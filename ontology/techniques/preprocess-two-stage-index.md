# Stage 1 (SIMD) only indexes structural character positions, stage 2 parses following the index; ondemand lazily parses only needed fields (`preprocess-two-stage-index`)

- Category: `preprocessing-reduction`
- Bottleneck: `dataloader-stall`, `preprocessing-cost`
- Repositories: 1

Also known as: Stage 1 (SIMD) builds only an index of structural-character positions and stage 2 interprets along the index, with ondemand lazily parsing only the needed fields

## Cases

### [simdjson/simdjson](../../analyses/simdjson__simdjson.md)

- Evidence: [src/generic/stage1/json_structural_indexer.h · json_structural_indexer](https://github.com/simdjson/simdjson/blob/0fd234a586ab04fd64b4e3e275503268df5dd194/src/generic/stage1/json_structural_indexer.h)
- Use in training: Lazily parse only the fields used from dataset records to cut data-loader CPU time

