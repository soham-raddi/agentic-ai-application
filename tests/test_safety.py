import pytest

from sandbox import safety

ALLOWED = [
    "print(df.head(20))",
    "result = df.groupby('Sex')['Survived'].mean()\nprint(result.to_string())",
    "import numpy as np\nimport pandas as pd\nx = np.sqrt(df['Fare']).round(2)",
    "import matplotlib.pyplot as plt\n"
    "df['Age'].hist()\n"
    "plt.savefig(f'charts/step_{1}.png', bbox_inches='tight')\n"
    "plt.close()",
    "from datetime import timedelta\nimport math, re\npat = re.compile(r'\\d+')",
    "top = df.sort_values('Fare', ascending=False).head(3)\nprint(top.to_string())",
    "s = df['Name'].str.len()\nprint(s.to_dict())",
    # banned names as plain strings or as assignment targets are harmless
    "label = 'open'\nprint('eval of results:', label)",
]

BANNED_IMPORTS = [
    "os", "sys", "subprocess", "socket", "shutil", "requests", "urllib",
    "http", "pathlib", "pickle", "importlib",
]
BANNED_CALLS = ["eval", "exec", "compile", "__import__", "open", "input"]
BANNED_WRITES = ["to_csv", "to_excel", "to_parquet", "to_pickle"]


@pytest.mark.parametrize("code", ALLOWED)
def test_allows_normal_pandas_code(code):
    assert safety.check(code) is None


@pytest.mark.parametrize("module", BANNED_IMPORTS)
def test_rejects_import(module):
    assert safety.check(f"import {module}") is not None
    assert safety.check(f"import {module} as m") is not None
    assert safety.check(f"import {module}.sub") is not None
    assert safety.check(f"from {module} import thing") is not None
    assert safety.check(f"from {module}.sub import thing") is not None


@pytest.mark.parametrize("name", BANNED_CALLS)
def test_rejects_call(name):
    assert safety.check(f"x = {name}('1')") is not None


def test_rejects_aliasing_a_banned_builtin():
    assert safety.check("f = open\nf('x.txt', 'w')") is not None


@pytest.mark.parametrize("attr", ["__class__", "__globals__", "__subclasses__", "__dict__", "__builtins__"])
def test_rejects_dunder_attribute(attr):
    assert safety.check(f"x = df.{attr}") is not None


@pytest.mark.parametrize("method", BANNED_WRITES)
def test_rejects_dataframe_writes(method):
    assert safety.check(f"df.{method}('out.bin')") is not None
    assert safety.check(f"df.head().{method}('out.bin')") is not None


@pytest.mark.parametrize("code", ["!dir", "%run evil.py", "get_ipython().system('dir')", "def f(:\n  pass"])
def test_rejects_shell_escapes_and_invalid_syntax(code):
    assert safety.check(code) is not None


def test_error_message_names_every_problem_with_line_numbers():
    message = safety.check("import os\nx = 1\ndf.to_csv('a.csv')")
    assert message.startswith("SafetyError")
    assert "line 1: import of 'os'" in message
    assert "line 3: 'to_csv'" in message
