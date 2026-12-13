# NSGA-II: deduplicate design vectors before sorting + cap first-front occupancy (default 0.5 N_pop) to prevent diversity collapse (`nsga2-dedup-front-cap`)

- Category: `multi-objective`
- Bottleneck: `sample-efficiency`
- Repositories: 1

Also known as: In NSGA-II, sort after removing duplicate design vectors + a first-front occupancy cap (default 0.5 N_pop) to prevent diversity collapse

## Cases

### [sandialabs/oso-airfoils](../../analyses/sandialabs__oso-airfoils.md)

- Evidence: [runfiles/ga_new_generation_mpi_nsga2_v2.py · _dedup_by_design_vector, front1_cap_fraction](https://github.com/sandialabs/oso-airfoils/blob/e13e09db489caeaeabb33d84bd58042de5fea63f/runfiles/ga_new_generation_mpi_nsga2_v2.py)
- Use in training: In multi-objective evolutionary search (e.g., reward-term weights), remove cloned individuals and limit the first-front share to keep search diversity.
- Pitfalls: When duplicate genes pile up in the first front, selection degenerates to crowding alone - the docs record an observed collapse case

