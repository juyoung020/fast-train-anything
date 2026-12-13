# volcengine/veScale — RaggedShard DTensor (partial)

Only the asymmetric/block sharding placement `RaggedShard(dims, local_units)` for DTensor and redistribute support are public, and the old 4D-parallel example is `legacy/`. An idea of aligning shard boundaries to blocks when combining optimizers whose block boundaries matter, such as block quantization and Muon, with FSDP (the veScale-FSDP paper arXiv 2602.22437). There is almost no training-loop speedup code.

Sources: https://github.com/volcengine/veScale/blob/d9a2957b94647b0cf1e840fe32ee274d4eb930fc/docs/texts/raggedshard.md , https://github.com/volcengine/veScale/blob/d9a2957b94647b0cf1e840fe32ee274d4eb930fc/README.md
