# ADR 0007: Module 3: a check node, a reviewer, and a guard that recomputes

- **Status:** accepted
- **Date:** 2026-11-25
- **Module:** Module 3 (Reflection)

## Context

Module 3 adds reflection to the Module 2b agent: an independent reviewer with a typed verdict, a
pure routing function that enforces the retry budgets, and a deterministic numeric guard
(SOURCE_MAP [S3.1]-[S3.5]). The sources (graphrag-benchmark's Sharadar analyst, MIR's
interrogation subgraph) run the guard inside the `answer` node and forbid the answer to compute
anything, because their agents have a compute tool. The course agent has none: the answer may
state a ratio or a change ("about 4.8 times"), so a guard that only looks for each number in the
evidence would reject correct answers. Module 2 left a ready failure: q3 answered "about 3.8x
(roughly 384%)" for NVIDIA's revenue (true ratio 4.84x; 384% is the increase).

## Decision

1. **Two new nodes on the 2b graph, nothing else rewired:** `answer → check → review`.
   `check` (no model call) runs the guard; `review` (one structured call) returns a
   `ReviewVerdict` that `route_review` turns into the next step. Both write `next`; the 2b
   router `route` reads it. A guard problem goes back to `answer` once, then ends
   `insufficient_evidence` ("could not be verified"). `retry_retrieval` goes back to
   `strategy`; the 2b round budget still applies, so a retry gets the rounds left or exactly one.
2. **The guard recomputes.** Every figure in the answer must match, at the precision written, a
   cited reported figure, a number in a cited passage, or the ratio, percent change, sum or
   difference of two cited reported figures. Cited references must exist. This is specific to
   financial figures, accepted because the course domain is investment research: the
   transferable idea is the shape (a deterministic check returns a `problem` string; the graph
   turns it into one bounded retry with that exact feedback), not the arithmetic.
3. **One counter per kind of retry, whoever asks:** `answer_retries` is shared by the guard and
   the reviewer; `retrieval_retries` by the reviewer alone. One of each by default.
4. **2b's `answer` node is reused unchanged;** `build_answer_message` appends `answer_feedback`
   when it is set (Module 2 never sets it).
5. **The two-pass example [S3.1] runs on q2:** list Tesla's battery-cell risks from fixed
   passages, then one "what did the list miss?" call; Python merges the lists and drops items
   whose reference was not among the passages shown.

## Alternatives considered

- *Guard inside `answer`, as in the sources:* one node fewer, but the deterministic reviewer is
  hidden in the diagram and harder to test as a node.
- *Forbid arithmetic in the answer and keep a match-only guard:* simpler and closer to the
  sources, but the ideal q3 answer ("about 4.8 times") would be rejected; adding a compute tool
  widens Module 3's scope.
- *A Module 3 copy of `answer`:* leaves Module 2 untouched, at the cost of a duplicated node.
- *Entity extraction for the two-pass example, as in Beyond GraphRAG:* this course does no
  extraction; the q2 risk list keeps the domain thread.

## Consequences

- Derived figures are checked only between reported figures (facts), not numbers inside
  passages: pairs of passage numbers would match almost anything. A figure built from three
  values, or written in words ("six times"), is not checked.
- An answer whose figures cannot be verified after one retry is discarded, not shown: an
  unverifiable figure is treated as worse than no answer.
- With a retrieval retry after a spent round budget, the grader reads "Round 5 of at most 4";
  left as is.

## Amendments (2026-11-25, while running it live)

- **The problem names the closest supported value**, when it is within a factor of two of the
  figure ("3.8x (closest supported: 4.8x = NVDA FY2025 Revenues / NVDA FY2023 Revenues)"), and
  asks not to mention the rejected figures at all. With "does not match" alone, the retry wrote
  "3.84x"; with the hint, it wrote "not 3.84x", which the guard rejected again. Beyond a factor of
  two no hint is given: the nearest value is then unrelated (a year that was never retrieved).
- **`give_up` keeps an insufficient draft's own text** (it already says why); a written draft is
  replaced. The reviewer's feedback is addressed to the system, not to the reader.
- **Module 2's grader is left as is, and taught (instructor's decision).** Live traces show that
  the wrong q3 ratios ("3.84x", "5.84x") are written by the 2b grader into the knowledge, and
  that the grader sometimes puts tool calls in square brackets (`[find_concepts: WMT, net
  income]`), which the answer may cite. The guard catches both because it checks the tool
  results, not the knowledge. The Module 3 notebook says so; a run may end q3
  `insufficient_evidence` when the retried answer is pulled back to the wrong knowledge.
