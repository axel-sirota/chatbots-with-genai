"""medassist.tools.agent_tools - the agent's tools with tightened descriptions + typed args.

Module 4 video 4 (tool-selection-descriptions). The model chooses a tool by reading its NAME and
DESCRIPTION (and, for an argument's meaning, the argument description). Plain docstrings work, but
Step 2 web-validation (June 2026) found that create_react_agent can drop docstring-only ARGUMENT
descriptions that a structured tool keeps; so where an argument's meaning must reach the model we
declare it on an explicit args_schema Pydantic model on the @tool (validated against langchain-core
1.4 / pydantic 2.13: @tool(args_schema=Model) with Field(description=...)).

Each tool here wraps the inherited Module 2/3/4 implementation by EXACT name (web_search, retrieve,
retrieve_local, remote_retrieve, the utilities) and only sharpens what the model reads:
  - retrieve         -> the LOCAL public medical-textbook index (grounding, cite the source)
  - remote_retrieve  -> the REMOTE public medical-textbook store (Pinecone), same corpus, hosted
  - retrieve_local   -> the user's OWN UPLOADED private files (never sent remote)
  - web_search       -> the public web, only for CURRENT / latest information
  - calculator / now / bmi -> small deterministic utilities

so "what does insulin do" retrieves (not web), "latest CDC guidance" web-searches, "what is in my
uploaded note" goes to retrieve_local, and "what is 2+2" uses the calculator.
"""

from __future__ import annotations

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from medassist.agent import graph as graph_mod
from medassist.tools import utilities


class _QueryArgs(BaseModel):
    """One free-text query argument shared by the retrieval/search tools."""

    query: str = Field(description="The user's medical question or search phrase, in plain words.")


@tool("retrieve", args_schema=_QueryArgs)
def retrieve(query: str) -> str:
    """Look up passages in the LOCAL public medical-textbook library and cite their sources.

    Use this FIRST for general medical or health knowledge questions (anatomy, conditions,
    medications, physiology). Do NOT use the web for these. For the user's own uploaded files use
    retrieve_local; for current/breaking information use web_search.
    """
    return graph_mod.retrieve(query)


@tool("remote_retrieve", args_schema=_QueryArgs)
def remote_retrieve(query: str) -> str:
    """Look up passages in the REMOTE public medical-textbook store (Pinecone) and cite their sources.

    Same public medical corpus as retrieve, but hosted in the managed remote store. Use it for the
    same kind of general medical knowledge questions when the deployment routes to the remote source.
    """
    from medassist.agent import medassist as medassist_agent

    return medassist_agent.remote_retrieve(query)


@tool("retrieve_local", args_schema=_QueryArgs)
def retrieve_local(query: str) -> str:
    """Look up passages in the user's OWN UPLOADED private files and cite their sources.

    Use this ONLY for questions about a document the user attached (a patient note, a lab report).
    These files are private and never leave the machine. For the public medical library use retrieve.
    """
    return graph_mod.retrieve_local(query)


@tool("web_search", args_schema=_QueryArgs)
def web_search(query: str) -> str:
    """Search the public web, ONLY for CURRENT or latest information not in the medical library.

    Use this for things that change over time (this season's vaccine guidance, a recent recall, a
    news event). For stable medical knowledge use retrieve; for the user's uploaded files use
    retrieve_local.
    """
    return graph_mod.web_search(query)


class _CalcArgs(BaseModel):
    """The arithmetic expression argument for the calculator tool."""

    expr: str = Field(description="A simple arithmetic expression, for example '2 + 2 * 3'.")


@tool("calculator", args_schema=_CalcArgs)
def calculator(expr: str) -> str:
    """Evaluate a simple arithmetic expression and return the result. Use for math, not medical facts."""
    return utilities.calculator(expr)


@tool("now")
def now() -> str:
    """Return the current date and time (ISO-8601). Use when the user asks what time or date it is."""
    return utilities.now()


class _BmiArgs(BaseModel):
    """The weight/height arguments for the BMI tool."""

    weight_kg: float = Field(description="Body weight in kilograms.")
    height_m: float = Field(description="Height in meters, for example 1.75.")


@tool("bmi", args_schema=_BmiArgs)
def bmi(weight_kg: float, height_m: float) -> float:
    """Compute body mass index (kg / m^2) from weight in kg and height in meters."""
    return utilities.bmi(weight_kg, height_m)


def agent_tools() -> list:
    """The tightened, structured tool set for the integrated agent (video 4).

    Same capabilities as default_tools, but each is a structured @tool with a clear name, a
    disambiguating description, and a typed args_schema so the model selects reliably.
    """
    return [retrieve, remote_retrieve, retrieve_local, web_search, calculator, now, bmi]
