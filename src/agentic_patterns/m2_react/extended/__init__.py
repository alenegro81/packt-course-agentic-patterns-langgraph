"""Module 2b: extended ReAct. One ReAct turn split into nodes (SOURCE_MAP [S2.5]-[S2.7]):

    analyse ─┬→ decline                                    (out_of_scope, common.answers)
             └→ strategy ─┬→ execute → evaluate ─┬→ strategy
                          └→ answer ←────────────┘

`strategy` plans tool calls without running them, `execute` runs them in plain Python, and
`evaluate` rewrites the growing knowledge, which replaces the raw results: `answer` never sees
them. State and schemas in `state`, prompts in `prompts`, nodes and routing in `nodes`; the
notebook wires the graph.
"""
