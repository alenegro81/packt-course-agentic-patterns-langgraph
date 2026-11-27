"""Module 4: plan-and-execute, three versions (SOURCE_MAP [S4.1]-[S4.5]).

- `v1_tutorial`: the LangGraph tutorial loop. Planner, a ReAct agent for step 1, a replanner that
  answers or returns the remaining steps; free-text steps, no budget.
- `v2_curated`: structured steps, a curated `knowledge` field, a flat `Act` with three moves
  (answer, continue, full replan) decided in Python within step and replan budgets.
- `v3_split`: plan once, validate in Python, run sub-questions in parallel waves under a shared
  model-call budget with a reserve, extract verified facts, answer, check, review.

The notebook wires the graphs.
"""
