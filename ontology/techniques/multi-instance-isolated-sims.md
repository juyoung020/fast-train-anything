# Parallel sims isolated by INSTANCE number in Docker network, subnet, and container names (`multi-instance-isolated-sims`)

- Category: `cpu-parallel`
- Bottleneck: `correctness-risk`, `wallclock-eval-cost`
- Repositories: 2

Also known as: For each evaluation, copy the XFOIL work folder into a UUID temp directory, run, then delete / Separate docker networks, subnets and container names by INSTANCE number for parallel sims

## Cases

### [JacopoPan/aerial-autonomy-stack](../../analyses/JacopoPan__aerial-autonomy-stack.md)

- Evidence: [aas-gym/src/aas_gym/aas_env.py · SIM_SUBNET / SIM_CONT_NAME (INSTANCE)](https://github.com/JacopoPan/aerial-autonomy-stack/blob/94a3edd012328f9181da41c08d5c2a3c097ca7e7/aas-gym/src/aas_gym/aas_env.py), [start_here/gym_run.py · vectorenv-speedup](https://github.com/JacopoPan/aerial-autonomy-stack/blob/94a3edd012328f9181da41c08d5c2a3c097ca7e7/start_here/gym_run.py)
- Use in training: Network-isolate instances of heavy SITL envs and parallelize with AsyncVectorEnv.
- Pitfalls: leftover containers must be force-cleaned for AsyncVectorEnv (force_container_cleanup)
- Pitfalls: reset is a container restart + 80 s unpaused run - episode reset cost is very high

```
self.SIM_SUBNET = f"{sim_parts[0]}.{int(sim_parts[1]) + self.INSTANCE}"
self.SIM_CONT_NAME = f"simulation-container-inst{self.INSTANCE}"
```

### [UCBCFD/AirDbM](../../analyses/UCBCFD__AirDbM.md)

- Evidence: [airfoil_wrapper.m · copyfile(airfoil_source_dir, i_string) / rmdir(i_string,'s')](https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/airfoil_wrapper.m)
- Use in training: Avoid working-directory conflicts when running file-based external solvers in parallel
- Pitfalls: Copying the whole directory (including the xfoil executable) and deleting it per evaluation - file I/O overhead

