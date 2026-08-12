"""Test suite for the run_python code interpreter tool.

These tests exercise the real thread-safe implementation in
``agent_server.code_interpreter`` (the module wired into the PyMentor agent),
not a stand-in. They run with NO live Databricks connection.
"""

import threading

from agent_server.code_interpreter import run_python


def test_run_python_captures_print_and_final_value():
    """Captures print output and returns the final expression's repr."""
    code = 'print("Hello, World!")\nx = 5 + 3\nx'
    assert run_python(code) == "Hello, World!\n8"


def test_run_python_returns_final_value_without_print():
    """A bare final expression returns its repr."""
    assert run_python("2 + 2") == "4"
    assert run_python("numbers = [1, 2, 3, 4, 5]\nsum(numbers)") == "15"


def test_run_python_captures_loop_output():
    """Loops execute and their output is captured."""
    code = "total = 0\nfor i in range(1, 6):\n    total += i\ntotal"
    assert run_python(code) == "15"


def test_run_python_returns_stdout_text():
    """print() output is captured across iterations."""
    code = "for i in range(3):\n    print(f'Number {i}')"
    result = run_python(code)
    assert "Number 0" in result and "Number 1" in result and "Number 2" in result


def test_run_python_reports_runtime_exception():
    """A runtime exception is reported, not raised to the caller."""
    assert "ZeroDivisionError" in run_python("1 / 0")
    assert "division by zero" in run_python("1 / 0")


def test_run_python_blocks_os_import():
    """import os fails because __import__ is not exposed."""
    assert "ImportError" in run_python("import os\nos.system('ls')")


def test_run_python_blocks_from_os_import():
    """from os import ... fails the same way."""
    assert "ImportError" in run_python("from os import path")


def test_run_python_blocks_subprocess_and_socket():
    """subprocess and socket imports are blocked."""
    assert "ImportError" in run_python("import subprocess")
    assert "ImportError" in run_python("import socket")


def test_run_python_blocks_importlib():
    """importlib is not reachable either."""
    assert "ImportError" in run_python("import importlib")


def test_run_python_blocks_direct_import_call():
    """__import__('os') is not defined in the sandbox."""
    assert "NameError" in run_python('__import__("os")')


def test_run_python_blocks_open_builtin():
    """open() is not exposed, so file access is impossible."""
    result = run_python("with open('/etc/passwd') as f:\n    print(f.read())")
    assert "NameError" in result
    assert "open" in result


def test_run_python_times_out_on_infinite_loop():
    """An infinite loop is cut off by the timeout, not hung."""
    result = run_python("while True:\n    pass", timeout_seconds=1)
    assert "timed out" in result.lower()


def test_run_python_reports_syntax_error():
    """Syntax errors are reported with location info."""
    result = run_python("def broken(\npass")
    assert "SyntaxError" in result


def test_run_python_reports_name_error():
    """Undefined names are reported."""
    result = run_python("print(undefined_variable)")
    assert "NameError" in result
    assert "undefined_variable" in result


def test_run_python_no_output_returns_empty_string():
    """Code with no output and no final expression returns an empty string."""
    assert run_python("x = 5") == ""


def test_run_python_rejects_non_string():
    """Non-string input is rejected gracefully."""
    assert "must be a string" in run_python(123)  # type: ignore[arg-type]


def test_run_python_rejects_oversized_code():
    """Code over the length limit is rejected."""
    # Build a code string that is actually longer than MAX_CODE_LENGTH (10k).
    oversized = "x = " + "1 + " * 10001 + "0"
    assert "too large" in run_python(oversized)


def test_run_python_safe_in_a_worker_thread():
    """REGRESSION: the tool must work in a worker thread (how uvicorn runs it).

    The original inline implementation used signal.alarm(), which raises
    ``ValueError: signal only works in main thread`` under uvicorn. This guards
    against that regression.
    """
    outcomes = {}

    def worker() -> None:
        try:
            outcomes["result"] = run_python("print(1 + 1)")
            outcomes["ok"] = True
        except Exception as exc:  # noqa: BLE001 - capture any failure the worker hits
            outcomes["ok"] = False
            outcomes["error"] = repr(exc)

    t = threading.Thread(target=worker)
    t.start()
    t.join(timeout=10)

    assert outcomes.get("ok") is True, f"run_python crashed in worker thread: {outcomes}"
    assert outcomes["result"] == "2"
