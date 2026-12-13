# mattpocock/skills (relevance: none)

- A repository collecting about 40 engineering skills for agents (diagnosis, TDD, review, spec writing, ticket splitting, etc.). No numerical code.
- The point to note is a single step 1 in `skills/engineering/diagnosing-bugs/SKILL.md`. Before guessing the cause, first build one fast (seconds), deterministic (fixed time and seed) command that captures the symptom exactly. Performance regressions are found by measuring a baseline first and then bisecting ("Measure first, fix second").
- Use in training: the training-fast-anything skill follows the same order. First build a fixed-seed step benchmark and an answer-comparison command, then optimize. The format of a per-step completion checklist can also be borrowed.
- Source: https://github.com/mattpocock/skills/blob/26fa27ad68141638ee4bc87a99b37dbca79a13da/skills/engineering/diagnosing-bugs/SKILL.md
