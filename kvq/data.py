"""Datasets and chat prompts shared by capture, calibration and evaluation.

KVQ_THINKING=0 / 1 sets the chat template's enable_thinking (Qwen3: the template thinks by default, and a
thinking answer does not fit the 512 / 1024-token budgets of calibration and GSM8K); unset leaves the
template's default, and templates without the variable (Qwen2.5) ignore it.
"""
import os
import random

from datasets import load_dataset

BOXED = "Please reason step by step, and put your final answer within \\boxed{}."


def aime24():
    ds = load_dataset("HuggingFaceH4/aime_2024", split="train")
    return [{"id": f"aime24-{r['id']}", "question": r["problem"], "answer": str(r["answer"])} for r in ds]


def gsm8k(n=None, seed=0):
    ds = load_dataset("openai/gsm8k", "main", split="test")
    rows = [{"id": f"gsm8k-{i}", "question": r["question"],
             "answer": r["answer"].split("####")[-1].strip().replace(",", "")} for i, r in enumerate(ds)]
    if n is not None:
        rows = random.Random(seed).sample(rows, n)
    return rows


def chat_kwargs():
    """chat_template_kwargs for LLM.chat / apply_chat_template (see the module docstring)."""
    v = os.environ.get("KVQ_THINKING")
    return {} if v is None else {"enable_thinking": v == "1"}


def math_messages(question):
    return [{"role": "user", "content": f"{question}\n{BOXED}"}]


def aime25():
    ds = load_dataset("MathArena/aime_2025", split="train")
    return [{"id": f"aime25-{r['problem_idx']}", "question": r["problem"], "answer": str(r["answer"])} for r in ds]


LETTERS = "ABCD"
MC_INSTRUCTION = ("Answer the multiple choice question above. Think step by step, then finish with a line of "
                  "the form \"Answer: X\" where X is one of A, B, C or D.")


def _mc_question(question, choices):
    return question.strip() + "\n\n" + "\n".join(f"{LETTERS[i]}) {c}" for i, c in enumerate(choices))


# MMLU subject -> subcategory -> supercategory, as in the benchmark's own categories.py.
MMLU_SUB = {
    "abstract_algebra": "math", "anatomy": "health", "astronomy": "physics", "business_ethics": "business",
    "clinical_knowledge": "health", "college_biology": "biology", "college_chemistry": "chemistry",
    "college_computer_science": "computer science", "college_mathematics": "math", "college_medicine": "health",
    "college_physics": "physics", "computer_security": "computer science", "conceptual_physics": "physics",
    "econometrics": "economics", "electrical_engineering": "engineering", "elementary_mathematics": "math",
    "formal_logic": "philosophy", "global_facts": "other", "high_school_biology": "biology",
    "high_school_chemistry": "chemistry", "high_school_computer_science": "computer science",
    "high_school_european_history": "history", "high_school_geography": "geography",
    "high_school_government_and_politics": "politics", "high_school_macroeconomics": "economics",
    "high_school_mathematics": "math", "high_school_microeconomics": "economics", "high_school_physics": "physics",
    "high_school_psychology": "psychology", "high_school_statistics": "math", "high_school_us_history": "history",
    "high_school_world_history": "history", "human_aging": "health", "human_sexuality": "culture",
    "international_law": "law", "jurisprudence": "law", "logical_fallacies": "philosophy",
    "machine_learning": "computer science", "management": "business", "marketing": "business",
    "medical_genetics": "health", "miscellaneous": "other", "moral_disputes": "philosophy",
    "moral_scenarios": "philosophy", "nutrition": "health", "philosophy": "philosophy", "prehistory": "history",
    "professional_accounting": "other", "professional_law": "law", "professional_medicine": "health",
    "professional_psychology": "psychology", "public_relations": "politics", "security_studies": "politics",
    "sociology": "culture", "us_foreign_policy": "politics", "virology": "health", "world_religions": "philosophy",
}
MMLU_SUPER = {
    "STEM": ("physics", "chemistry", "biology", "computer science", "math", "engineering"),
    "humanities": ("history", "philosophy", "law"),
    "social sciences": ("politics", "culture", "economics", "geography", "psychology"),
    "other": ("other", "business", "health"),
}


def mmlu_category(subject):
    sub = MMLU_SUB[subject]
    return next(k for k, v in MMLU_SUPER.items() if sub in v)


def mmlu(n=None, seed=0):
    """All 14,042 MMLU test questions (cais/mmlu), zero-shot."""
    ds = load_dataset("cais/mmlu", "all", split="test")
    rows = [{"id": f"mmlu-{i}", "question": _mc_question(r["question"], r["choices"]),
             "answer": LETTERS[r["answer"]], "category": mmlu_category(r["subject"]), "subject": r["subject"]}
            for i, r in enumerate(ds)]
    if n is not None:
        rows = random.Random(seed).sample(rows, n)
    return rows


def gpqa(config="gpqa_diamond", seed=0):
    """GPQA from a local JSON copy of the gated Hub dataset Idavidrein/gpqa, at /cache/data/gpqa_<config>.json.
    The four options are shuffled with a fixed per-question seed, so every run sees the same order."""
    import json

    rows = []
    for r in json.load(open(f"/cache/data/gpqa_{config}.json")):
        opts = [(r["Correct Answer"], True)] + [(r[f"Incorrect Answer {i}"], False) for i in (1, 2, 3)]
        random.Random(f"{seed}-{r['Record ID']}").shuffle(opts)
        rows.append({"id": f"gpqa-{r['Record ID']}", "question": _mc_question(r["Question"], [o.strip() for o, _ in opts]),
                     "answer": LETTERS[[ok for _, ok in opts].index(True)], "category": r["High-level domain"]})
    return rows


CEVAL_INSTRUCTION = ("请回答上面的单项选择题。先逐步思考，最后单独一行写 \"Answer: X\"，X 是 A、B、C、D 之一。")


def ceval(n=None, seed=0):
    """C-Eval val split (ceval/ceval-exam, 52 subjects, 1,346 questions with answers; the test split has none)."""
    from datasets import get_dataset_config_names

    rows = []
    for subject in sorted(get_dataset_config_names("ceval/ceval-exam")):
        for r in load_dataset("ceval/ceval-exam", subject, split="val"):
            rows.append({"id": f"ceval-{subject}-{r['id']}", "question": _mc_question(r["question"], [r[c] for c in "ABCD"]),
                         "answer": r["answer"].strip(), "category": subject})
    if n is not None:
        rows = random.Random(seed).sample(rows, n)
    return rows


def humaneval():
    ds = load_dataset("openai/openai_humaneval", split="test")
    return [{"id": r["task_id"], "prompt": r["prompt"], "test": r["test"], "entry_point": r["entry_point"],
             "answer": ""} for r in ds]


HUMANEVAL_INSTRUCTION = ("Write a complete Python implementation of the function below. Return the full function, "
                         "with its signature and any imports it needs, in a single ```python code block.")


def messages(task, row):
    """Chat prompt for one row of a task."""
    if task in ("gsm8k", "aime24", "aime25"):
        return math_messages(row["question"])
    if task in ("mmlu", "gpqa"):
        return [{"role": "user", "content": f"{row['question']}\n\n{MC_INSTRUCTION}"}]
    if task == "ceval":
        return [{"role": "user", "content": f"{row['question']}\n\n{CEVAL_INSTRUCTION}"}]
    if task == "humaneval":
        return [{"role": "user", "content": f"{HUMANEVAL_INSTRUCTION}\n\n```python\n{row['prompt']}```"}]
    raise ValueError(task)


def load(task, n=None):
    if task == "gsm8k":
        return gsm8k(n)
    if task == "mmlu":
        return mmlu(n)
    if task == "ceval":
        return ceval(n)
    rows = {"aime24": aime24, "aime25": aime25, "gpqa": gpqa, "humaneval": humaneval}[task]()
    return rows if n is None else rows[:n]
