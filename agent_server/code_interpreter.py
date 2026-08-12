import ast
import contextlib
import io
import logging
import threading
from types import CodeType

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_SECONDS = 5.0
MAX_CODE_LENGTH = 10_000

# Whitelisted builtins. Deliberately excludes anything that can reach the
# filesystem or network: no `open`, no `__import__`, no `input`, no `exec/eval`.
_SAFE_BUILTINS: dict[str, object] = {
    "print": print,
    "len": len,
    "range": range,
    "int": int,
    "float": float,
    "str": str,
    "list": list,
    "dict": dict,
    "set": set,
    "tuple": tuple,
    "sum": sum,
    "min": min,
    "max": max,
    "abs": abs,
    "round": round,
    "enumerate": enumerate,
    "zip": zip,
    "sorted": sorted,
    "reversed": reversed,
    "bool": bool,
    "type": type,
    "True": True,
    "False": False,
    "None": None,
    # Exception classes are plain objects (no fs/network access) and show up a lot
    # in teaching, so they are safe to expose.
    "Exception": Exception,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "KeyError": KeyError,
    "IndexError": IndexError,
    "ZeroDivisionError": ZeroDivisionError,
    "NameError": NameError,
    "AssertionError": AssertionError,
    "RuntimeError": RuntimeError,
}


class _SnippetResult:
    def __init__(self) -> None:
        self.value: str | None = None
        self.completed = False


def _execute_snippet(
    compiled: CodeType | None,
    final_expr: ast.expr | None,
    globals_dict: dict[str, object],
    stdout: io.StringIO,
    holder: _SnippetResult,
) -> None:
    try:
        with contextlib.redirect_stdout(stdout):
            if compiled is not None:
                exec(compiled, globals_dict)  # noqa: S102 - intended sandboxed execution
            if final_expr is not None:
                value = eval(
                    compile(ast.Expression(body=final_expr), "<learner_code>", "eval"),
                    globals_dict,
                )
                if value is not None:
                    holder.value = repr(value)
        holder.completed = True
    except BaseException as exc:  # noqa: BLE001 - must trap ALL exceptions from learner code
        holder.value = f"{type(exc).__name__}: {exc}"
        holder.completed = True


def _run_code(
    code: str,
    globals_dict: dict[str, object],
    stdout: io.StringIO,
    timeout_seconds: float,
) -> str:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError: {exc.msg} (line {exc.lineno})"

    # The last statement, if a bare expression, is evaluated and its repr returned.
    final_expr: ast.expr | None = None
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        final_expr = tree.body[-1].value
        tree.body = tree.body[:-1]

    compiled = compile(tree, "<learner_code>", "exec") if tree.body else None

    holder = _SnippetResult()
    thread = threading.Thread(
        target=_execute_snippet,
        args=(compiled, final_expr, globals_dict, stdout, holder),
        daemon=True,
    )
    thread.start()
    thread.join(timeout_seconds)
    if thread.is_alive():
        # The daemon thread is abandoned so an infinite loop can't hang the
        # process; it will not outlive the interpreter.
        return f"Execution timed out after {timeout_seconds:g}s."
    return holder.value or ""


def run_python(code: str, timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS) -> str:
    """Execute a small Python snippet in a restricted sandbox and return the result.

    This is the code-interpreter pattern used by the PyMentor agent: learners can
    paste a snippet and see what it prints without running it on their own machine.

    Safety properties:
    - The snippet runs against a restricted globals dict whose builtins are a small
      whitelist (``print``, ``len``, arithmetic helpers, ...). Nothing that touches
      the filesystem or network is exposed; in particular ``__import__`` and ``open``
      are absent, so ``import os`` / ``open(...)`` fail instead of executing.
    - stdout is captured with an ``io.StringIO``.
    - The code runs in a worker thread guarded by a timeout, so an infinite loop
      cannot hang the server process.

    Returns a plain string: captured stdout plus the ``repr`` of the value of the
    final expression, or the exception type + message.
    """
    if not isinstance(code, str):
        return "Error: code must be a string."
    if len(code) > MAX_CODE_LENGTH:
        return f"Error: code snippet too large ({len(code)} chars, max {MAX_CODE_LENGTH})."

    globals_dict: dict[str, object] = {"__builtins__": _SAFE_BUILTINS}
    stdout = io.StringIO()
    result = _run_code(code, globals_dict, stdout, timeout_seconds)
    output = stdout.getvalue()
    return f"{output}{result}".rstrip()
