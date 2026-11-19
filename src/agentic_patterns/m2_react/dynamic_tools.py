"""Module 2a: tools generated at run time from a JSON catalogue of parameterised Cypher queries.

Adding a tool means adding a catalogue entry: a name, a description (the tool's only prompt), a
query and its parameters. The risk is the same as with any tool: the description *is* the routing
logic, so tools that overlap must say when to use the other one ("use X instead").

Adapted from nlq `notebooks/alessandro/04_test_planner.ipynb` (`_make_tool`) and its
`tool_definitions.json`; the catalogue is rewritten for the course graph.
"""

import json
from pathlib import Path
from typing import Annotated, Any

from langchain_core.tools import StructuredTool
from pydantic import Field, create_model

from agentic_patterns.clients import run_query
from agentic_patterns.common.retrieval import Runner

CATALOGUE = Path(__file__).with_name("cypher_tools.json")

_TYPES: dict[str, type] = {"string": str, "integer": int, "number": float, "boolean": bool}


def make_tool(definition: dict[str, Any], *, run: Runner = run_query) -> StructuredTool:
    """A tool that runs `definition["query"]` with the model's arguments as parameters and
    returns the rows as JSON."""
    fields: dict[str, Any] = {
        name: (
            Annotated[_TYPES[spec.get("type", "string")], Field(description=spec["description"])],
            ...,  # required: a missing argument is a validation error, not a None in the query
        )
        for name, spec in definition.get("parameters", {}).items()
    }
    args_schema = create_model(f"{definition['name']}_args", **fields)
    query = definition["query"]

    def _run(**kwargs: Any) -> str:
        return json.dumps(run(query, kwargs), default=str)

    return StructuredTool.from_function(
        _run, name=definition["name"], description=definition["description"],
        args_schema=args_schema,
    )


def load_catalogue(path: Path = CATALOGUE, *, run: Runner = run_query) -> list[StructuredTool]:
    return [make_tool(d, run=run) for d in json.loads(path.read_text())]
