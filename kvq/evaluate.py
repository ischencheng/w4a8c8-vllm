"""Answer extraction and scoring for the accuracy runs."""
import math
import re


def last_boxed(text):
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k]
    return None


def normalize_number(s):
    if s is None:
        return None
    s = s.replace("\\!", "").replace(",", "").replace("$", "").replace("\\%", "").strip()
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    s = re.sub(r"^\\?\(|\\?\)$", "", s).strip()
    m = re.findall(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return s
    x = float(m[-1])
    if not math.isfinite(x):  # a runaway digit string (degenerate output) overflows float
        return m[-1]
    return str(int(x)) if x == int(x) else str(x)


def math_correct(text, answer):
    pred = last_boxed(text)
    if pred is None:
        nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
        pred = nums[-1] if nums else None
    return normalize_number(pred) == normalize_number(answer)


# The last "Answer: X" / "answer is X" / \boxed{X} in the text; letters A-D only.
_CHOICE = re.compile(r"(?i:answer)\s*(?:is)?\s*[:：]?\s*[*_]*\s*\(?\s*([A-D])\b"
                     r"|\\boxed\{\s*\(?([A-D])\)?\s*\}|\\text\{\s*\(?([A-D])\)?\s*\}")


def choice_pred(text):
    last = None
    for m in _CHOICE.finditer(text):
        last = next(g for g in m.groups() if g)
    return last


def code_block(text):
    """The first fenced code block that defines a function, else the first block, else the text."""
    blocks = re.findall(r"```[ \t]*(?:python|py|Python|python3)?[ \t]*\n(.*?)```", text, re.S)
    if not blocks:  # an unterminated fence (output cut at max_tokens)
        m = re.search(r"```[ \t]*(?:python|py|Python|python3)?[ \t]*\n(.*)", text, re.S)
        blocks = [m.group(1)] if m else []
    for b in blocks:
        if re.search(r"^\s*def ", b, re.M):
            return b
    return blocks[0] if blocks else text


def humaneval_program(row, text):
    """Program that runs the HumanEval tests on a chat answer. The prompt goes first: its helper
    functions and imports stay defined, and its docstring-only stub is valid Python that the
    answer's full definition replaces. An answer that is only a body is appended to the stub."""
    code = code_block(text)
    if re.search(rf"^\s*def {re.escape(row['entry_point'])}\s*\(", code, re.M):
        body = row["prompt"] + "\n\n" + code
    else:
        body = row["prompt"] + code
    return body + "\n\n" + row["test"] + f"\n\ncheck({row['entry_point']})\n"


def run_program(program, timeout=15.0):
    """Run a test program in a fresh interpreter; True if it exits 0 within the timeout."""
    import os
    import subprocess
    import sys
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "prog.py")
        with open(path, "w") as f:
            f.write(program)
        try:
            r = subprocess.run([sys.executable, path], cwd=d, capture_output=True, timeout=timeout,
                               stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        return r.returncode == 0, r.stderr.decode(errors="replace")[-300:]
