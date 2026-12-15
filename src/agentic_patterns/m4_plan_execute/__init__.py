"""Module 4: plan-and-execute, three versions (SOURCE_MAP [S4.1]-[S4.5]).

- `v1_fixed_plan`: plan once, execute one step at a time with a ReAct agent, and a checker that
  answers or continues; Python advances the plan. (The LangGraph tutorial lets this node rewrite
  the remaining plan instead.)
- `v2_curated`: structured steps, a curated `knowledge` field, a flat `Act` with three moves
  (answer, continue, replan with feedback) decided in Python within step and replan budgets.
- `v3_subquestions`: the planner declines out-of-scope questions or writes sub-questions; one
  Module 3 agent per sub-question, in parallel with `Send`; a joiner that answers or sends what is
  missing back to the planner, within a round budget.

The notebook wires the graphs.
"""
