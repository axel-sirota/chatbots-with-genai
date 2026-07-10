"""medassist.tools.schemas - turn a plain Python function into a model tool schema.

Video 3 teaches tool-calling. The model needs a description of each tool it may call: a name, a
human description, and a JSON-schema of parameters. tool_spec(fn) builds exactly that shape (the
OpenAI / LiteLLM "tools" format) from a plain function, using its name, docstring, and a simple
parameter mapping. Later videos register web_search, file_search, and the small utilities this way.
"""

from __future__ import annotations

import inspect
from typing import Callable

# Map Python annotations to JSON-schema types (simple, enough for Module 2's tools).
_JSON_TYPES = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
}


def tool_spec(fn: Callable, description: str | None = None) -> dict:
    """Build the model tool schema for a plain Python function.

    Returns the OpenAI/LiteLLM tool shape:
        {"type": "function",
         "function": {"name", "description", "parameters": <JSON schema>}}
    The description defaults to the function's docstring first line. Parameters come from the
    signature; parameters without a default are marked required.
    """
    sig = inspect.signature(fn)
    desc = description or (inspect.getdoc(fn) or fn.__name__).split("\n", 1)[0]

    properties: dict[str, dict] = {}
    required: list[str] = []
    for name, param in sig.parameters.items():
        json_type = _JSON_TYPES.get(param.annotation, "string")
        properties[name] = {"type": json_type}
        if param.default is inspect.Parameter.empty:
            required.append(name)

    return {
        "type": "function",
        "function": {
            "name": fn.__name__,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }
