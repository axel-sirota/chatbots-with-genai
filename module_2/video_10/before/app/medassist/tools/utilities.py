"""medassist.tools.utilities - a few small utility tools.

Video 8 proves the tool pattern extends cheaply: three tiny tools the agent can call. calculator for
simple arithmetic, now() for the current date/time, and bmi() for a body-mass-index calculation (a
common informational request for a medical assistant).
"""

from __future__ import annotations

import ast
import datetime as _dt
import operator

# Safe arithmetic: only these operators, evaluated over a parsed AST (no eval of arbitrary code).
_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.Mod: operator.mod,
}


def _eval_node(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("unsupported expression")


def calculator(expr: str) -> str:
    """Evaluate a simple arithmetic expression (e.g. '2 + 2 * 3') and return the result as a string."""
    try:
        value = _eval_node(ast.parse(expr, mode="eval").body)
        return str(value)
    except (ValueError, SyntaxError, ZeroDivisionError, TypeError, RecursionError):
        return f"Error: could not evaluate '{expr}'."


def now() -> str:
    """Return the current date and time as an ISO-8601 string."""
    return _dt.datetime.now().isoformat(timespec="seconds")


def bmi(weight_kg: float, height_m: float) -> float:
    """Compute body mass index (kg / m^2). Returns -1.0 for a zero or invalid height."""
    if height_m is None or height_m <= 0:
        return -1.0
    return round(weight_kg / (height_m * height_m), 1)
