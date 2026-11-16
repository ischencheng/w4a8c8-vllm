"""Answer extraction and HumanEval execution used by scripts/run_eval.py (CPU only)."""
import pytest

from kvq import evaluate


@pytest.mark.parametrize("text,pred", [
    ("so the answer is (B).", "B"),
    ("Answer: C\n", "C"),
    ("**Answer: D**", "D"),
    ("Answer:**A**", "A"),
    ("Option A looks wrong. Answer: B", "B"),
    ("Answer: A at first... Answer: C", "C"),
    (r"\boxed{C}", "C"),
    (r"$\boxed{\text{D}}$", "D"),
    ("The answer is: (A) because", "A"),
    ("no idea", None),
    ("final answer: a", None),
])
def test_choice_pred(text, pred):
    assert evaluate.choice_pred(text) == pred


ROW = {"prompt": "from typing import List\n\n\ndef helper(x):\n    return x + 1\n\n\ndef f(a: int) -> int:\n"
                 "    \"\"\"Add two.\"\"\"\n",
       "test": "def check(c):\n    assert c(1) == 3\n    assert c(5) == 7\n", "entry_point": "f"}


@pytest.mark.parametrize("answer,ok", [
    ("Here:\n```python\ndef f(a: int) -> int:\n    return helper(a) + 1\n```\nDone.", True),  # full function
    ("```python\n    return helper(a) + 1\n```", True),                                       # body only
    ("```python\nimport math\n\ndef f(a):\n    return a + 2\n```", True),
    ("```python\ndef f(a):\n    return a\n```", False),                                      # wrong
    ("```python\ndef f(a):\n    while True:\n        pass\n```", False),                     # timeout
    ("```python\ndef f(a):\n    return a + 2\n", True),                                       # fence cut off
    ("I cannot do that.", False),
])
def test_humaneval_program(answer, ok):
    assert evaluate.run_program(evaluate.humaneval_program(ROW, answer), timeout=3)[0] is ok


def test_code_block_prefers_function():
    text = "```\npip install x\n```\nthen\n```python\ndef f(a):\n    return a\n```"
    assert evaluate.code_block(text).startswith("def f")
