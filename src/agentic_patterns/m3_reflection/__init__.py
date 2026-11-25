"""Module 3: reflection as two calls, a generator and an independent reviewer, with a typed
verdict and a pure routing function (SOURCE_MAP [S3.1]-[S3.5]). The 2b graph gets two nodes:

    ... → answer → check ─┬→ answer      (guard problem, answer retry left)
                          ├→ review ─┬→ strategy   (retry_retrieval)
                          │          ├→ answer     (retry_answer)
                          │          └→ END        (finalised by route_review)
                          └→ END       (unverifiable, or insufficient with no retry left)

`two_pass` is the graph-free version (one bounded "what did you miss?" pass); `guard` the
deterministic check; `verdict` the reviewer's schema and `route_review`; `prompts`, `state` and
`nodes` the rest. The notebook wires the graph.
"""
