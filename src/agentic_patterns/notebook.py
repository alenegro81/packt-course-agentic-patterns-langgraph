"""Helpers for the course notebooks: an environment check and graph drawing.

Nothing here is part of a pattern; it keeps setup noise out of the teaching cells.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from agentic_patterns.config import settings


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str


def _run(name: str, probe: Callable[[], str], fix: str) -> Check:
    try:
        return Check(name, True, probe())
    except Exception as exc:  # noqa: BLE001 — a check reports every failure, whatever its type
        return Check(name, False, f"{type(exc).__name__}: {exc}"[:300] + f"\n      fix: {fix}")


def _llm() -> str:
    from agentic_patterns.clients import get_llm

    reply = get_llm().invoke("Reply with the single word OK.")
    return f"{settings.llm_provider} / {settings.llm_model}: {str(reply.content).strip()[:40]!r}"


def _neo4j() -> str:
    from agentic_patterns.clients import get_driver, run_query

    get_driver().verify_connectivity()
    version = run_query("CALL dbms.components() YIELD versions RETURN versions[0] AS v")[0]["v"]
    return f"{settings.neo4j_uri}, database '{settings.neo4j_database}', Neo4j {version}"


def _dataset() -> str:
    from agentic_patterns.clients import run_query

    counts = {
        label: run_query(f"MATCH (n:{label}) RETURN count(n) AS n")[0]["n"]
        for label in ("Company", "Filing", "Chunk", "Fact")
    }
    if not counts["Chunk"]:
        raise RuntimeError("the course graph is empty")
    return ", ".join(f"{n:,} {label}" for label, n in counts.items())


def _edgar() -> str:
    from agentic_patterns.edgar import get_edgar_client, load_submissions

    name = load_submissions(get_edgar_client(), "104169").name
    return f"reachable (Walmart's CIK resolves to {name!r})"


def check_setup(edgar: bool = True) -> list[Check]:
    """Check the LLM, Neo4j, the course graph and (optionally) SEC EDGAR, and print one line
    each."""
    checks = [
        _run("LLM", _llm, "set LLM_PROVIDER, LLM_MODEL and the provider's key in .env"),
        _run("Neo4j", _neo4j, "start Neo4j; set NEO4J_URI, NEO4J_PASSWORD, NEO4J_DATABASE"),
        _run("Course graph", _dataset, "run: python scripts/build_dataset.py load"),
    ]
    if edgar:
        checks.append(_run("SEC EDGAR", _edgar, "set EDGAR_USER_AGENT in .env; check network"))
    for c in checks:
        print(f"{'✅' if c.ok else '❌'} {c.name:<13} {c.detail}")
    return checks


def show_table(rows: list[dict[str, Any]], max_chars: int = 120) -> None:
    """Render query rows as a Markdown table; long values are cut to `max_chars`."""
    from IPython.display import Markdown, display

    if not rows:
        display(Markdown("*(no rows)*"))
        return

    def cell(value: Any) -> str:
        text = " ".join(str(value).split()).replace("|", "\\|")
        return text if len(text) <= max_chars else text[: max_chars - 1] + "…"

    header = list(rows[0])
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *("| " + " | ".join(cell(row.get(k)) for k in header) + " |" for row in rows),
    ]
    display(Markdown("\n".join(lines)))


def show_messages(messages: list[Any], max_chars: int = 240) -> None:
    """Print a conversation one line per message: the tool calls an AI turn makes, the start of
    every other message's text."""
    import json

    for m in messages:
        if m.type == "ai" and m.tool_calls:
            for call in m.tool_calls:
                args = json.dumps(call["args"], ensure_ascii=False)
                print(f"{'AI → call':<11} {call['name']}({args})"[:max_chars])
            continue
        label = {"human": "Human", "ai": "AI", "system": "System"}.get(m.type, f"Tool {m.name}")
        text = " ".join(str(m.content).split())
        print(f"{label:<11} {text}"[: max_chars + 12])


def show_source(*objects: Any) -> None:
    """Show the source code of functions or classes kept in `src/`, so the notebook teaches the
    one copy that later modules import."""
    import inspect

    from IPython.display import Markdown, display

    code = "\n\n".join(inspect.getsource(obj).rstrip() for obj in objects)
    display(Markdown(f"```python\n{code}\n```"))


def show_graph(app: Any) -> None:
    """Draw a compiled graph. The PNG is rendered by the mermaid.ink web service; offline, the
    Mermaid source is shown instead (paste it into https://mermaid.live)."""
    from IPython.display import Image, Markdown, display

    graph = app.get_graph()
    try:
        display(Image(graph.draw_mermaid_png()))
    except Exception:  # noqa: BLE001 — no network, or the service is down
        display(Markdown(f"```mermaid\n{graph.draw_mermaid()}\n```"))
