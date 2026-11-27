"""Module 4 v3: the split-call variant (SOURCE_MAP [S4.3], [S4.4]).

    analyse ─┬→ decline
             └→ plan → execute → extract → answer → check ─┬→ answer
                          ^                                ├→ review ─┬→ execute (targeted)
                          └────────────────────────────────┘          ├→ answer
                                                                      └→ END

The planner runs once; `validate_plan` corrects its plan; `execute` runs one bounded loop per
sub-question in dependency waves, under one `CallCounter` that keeps a reserve for the stages
after it; `extract` keeps only facts whose figures the evidence states; the answer sees those
facts only. `check` is Module 3's node; `review` is Module 3's reviewer with a targeted retry.
`send` is the same fan-out with LangGraph's `Send`. The notebook wires the graphs.
"""
