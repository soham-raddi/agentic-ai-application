"""AST-based safety check for generated code (SPEC §5.4).

This is a guard against an LLM's honest mistakes, not a security boundary:
a denylist over Python source can be bypassed by a determined adversary.
Real isolation is the Docker sandbox planned for v2.
"""
from __future__ import annotations

import ast

BANNED_IMPORTS = frozenset({
    "os", "sys", "subprocess", "socket", "shutil", "requests", "urllib",
    "http", "pathlib", "pickle", "importlib",
})

# Rejected wherever the name is read, not only when called, so that
# `f = open; f(...)` is caught too. `get_ipython` is not in the spec's list
# but gives shell access (`get_ipython().system(...)`) inside a kernel.
BANNED_NAMES = frozenset({
    "eval", "exec", "compile", "__import__", "open", "input", "get_ipython",
})

BANNED_METHODS = frozenset({"to_csv", "to_excel", "to_parquet", "to_pickle"})


def _is_dunder(name: str) -> bool:
    return len(name) > 4 and name.startswith("__") and name.endswith("__")


def violations(code: str) -> list[str]:
    """Every problem found, in source order. Empty list means the code is allowed."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        # Also the path that rejects IPython magics and `!shell` lines,
        # which are not valid Python but would run in the kernel.
        return [f"line {exc.lineno}: syntax error: {exc.msg}"]

    found: list[tuple[int, str]] = []

    def add(node: ast.AST, message: str) -> None:
        line = getattr(node, "lineno", 0)
        found.append((line, f"line {line}: {message}"))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in BANNED_IMPORTS:
                    add(node, f"import of '{root}' is not allowed")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if node.level or root in BANNED_IMPORTS:
                add(node, f"import from '{node.module or '.'}' is not allowed")
        elif isinstance(node, ast.Name):
            if node.id in BANNED_NAMES and isinstance(node.ctx, ast.Load):
                add(node, f"use of '{node.id}' is not allowed")
        elif isinstance(node, ast.Attribute):
            if _is_dunder(node.attr):
                add(node, f"access to dunder attribute '{node.attr}' is not allowed")
            elif node.attr in BANNED_METHODS:
                add(node, f"'{node.attr}' is not allowed (no file writes other than charts)")

    return [message for _, message in sorted(set(found))]


def check(code: str) -> str | None:
    """None if the code may run, otherwise an error message to return as `error`."""
    problems = violations(code)
    if not problems:
        return None
    return "SafetyError: code was not executed.\n" + "\n".join(problems)
