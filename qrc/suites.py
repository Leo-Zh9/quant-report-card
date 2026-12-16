import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from . import ifeval
from .config import DATA
from .data import wikitext

ANSWER = re.compile(r"answer\s*(?:is)?\s*[:：]?\s*\**\s*(.+)", re.I)


def load(name: str) -> list:
    return [json.loads(l) for l in (DATA / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def final_answer(text: str) -> str:
    hits = ANSWER.findall(text)
    return (hits[-1] if hits else text.strip().splitlines()[-1] if text.strip() else "").strip().strip("*. ")


def user(text: str) -> list:
    return [{"role": "user", "content": text}]


# --- coding: HumanEval, executed against the reference tests -------------------------------------

def coding_request(it):
    return {"messages": user(
        "Complete this Python function. Reply with the full function, including the signature and any "
        "imports it needs, in a single ```python block and nothing else.\n\n```python\n" + it["prompt"] + "```"),
        "max_tokens": 1024}


def _code(text: str, entry: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    for b in blocks:
        if f"def {entry}" in b:
            return b
    return blocks[0] if blocks else text


def coding_score(it, resp):
    code = _code(resp["content"], it["entry_point"])
    header = "\n".join(l for l in it["prompt"].splitlines() if l.startswith(("import ", "from ")))
    if f"def {it['entry_point']}" not in code:
        code = it["prompt"] + code
    program = f"{header}\n{code}\n\n{it['test']}\n\ncheck({it['entry_point']})\n"
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "prog.py"
        f.write_text(program, encoding="utf-8")
        try:
            ok = subprocess.run([sys.executable, "-I", str(f)], cwd=d, capture_output=True, timeout=20).returncode == 0
        except subprocess.TimeoutExpired:
            ok = False
    return ok


# --- math: GSM8K ---------------------------------------------------------------------------------

def math_request(it):
    return {"messages": user(it["question"] + "\n\nShow brief working, then end with a final line "
                             "of the form 'Answer: <number>'."), "max_tokens": 768}


def _number(s: str):
    nums = re.findall(r"-?\d[\d,]*\.?\d*", s)
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", "").rstrip("."))
    except ValueError:
        return None


def math_score(it, resp):
    got = _number(final_answer(resp["content"])) or _number(resp["content"])
    return got is not None and abs(got - float(it["answer"])) < 1e-6


# --- reasoning: BIG-Bench Hard -------------------------------------------------------------------

def reasoning_request(it):
    return {"messages": user(it["input"] + "\n\nThink step by step briefly, then end with a final line "
                             "of the form 'Answer: <answer>'."), "max_tokens": 1024}


def _norm(s: str) -> str:
    return re.sub(r"[\s\.\*`'\"]", "", s).lower()


def reasoning_score(it, resp):
    got, want = final_answer(resp["content"]), it["target"]
    if re.fullmatch(r"\([A-Z]\)", want):
        m = re.search(r"\(?\b([A-R])\b\)?", got)
        return bool(m) and m.group(1) == want[1]
    if it["task"] == "multistep_arithmetic_two":
        return _number(got) == float(want)
    return _norm(got).startswith(_norm(want)) and len(_norm(got)) <= len(_norm(want)) + 1


# --- instruction following: IFEval (prompt-level strict) -----------------------------------------

def instruct_request(it):
    return {"messages": user(it["prompt"]), "max_tokens": 1280}


def instruct_score(it, resp):
    return all(ifeval.check(resp["content"], it["instruction_id_list"], it["kwargs"]))


# --- tool calling: BFCL simple + multiple (AST match) --------------------------------------------

TYPES = {"dict": "object", "float": "number", "tuple": "array", "any": None, "int": "integer", "bool": "boolean"}


def _schema(s):
    if isinstance(s, dict):
        out = {}
        for k, v in s.items():
            if k == "type" and isinstance(v, str):
                t = TYPES.get(v, v)
                if t:
                    out[k] = t
            elif k == "optional" and isinstance(v, bool):
                continue
            else:
                out[k] = _schema(v)
        return out
    if isinstance(s, list):
        return [_schema(x) for x in s]
    return s


def _fname(n):
    return n.replace(".", "_")


def tools_request(it):
    tools = [{"type": "function", "function": {"name": _fname(f["name"]), "description": f["description"],
                                               "parameters": _schema(f["parameters"])}} for f in it["functions"]]
    return {"messages": it["messages"], "tools": tools, "max_tokens": 512}


def _sval(s):
    return re.sub(r"[ ,./\-_*^]", "", str(s)).lower()


def _match(got, allowed):
    for a in allowed:
        if a == "":
            continue
        if isinstance(a, bool) or isinstance(got, bool):
            if got is a:
                return True
        elif isinstance(a, (int, float)) and isinstance(got, (int, float)):
            if abs(got - a) < 1e-9:
                return True
        elif isinstance(a, str) and isinstance(got, str):
            if _sval(a) == _sval(got):
                return True
        elif isinstance(a, list) and isinstance(got, list):
            if len(a) == len(got) and all(_match(g, [x]) for g, x in zip(got, a)):
                return True
        elif isinstance(a, dict) and isinstance(got, dict):
            if set(got) <= set(a) and all(_match(got[k], v if isinstance(v, list) else [v]) for k, v in got.items()) \
                    and all(k in got or "" in (v if isinstance(v, list) else [v]) for k, v in a.items()):
                return True
    return False


def tools_score(it, resp):
    calls = resp["tool_calls"]
    if len(calls) != 1:
        return False
    (want_name, want_args), = it["answer"][0].items()
    if calls[0]["name"] != _fname(want_name):
        return False
    args = calls[0]["arguments"]
    if not isinstance(args, dict) or set(args) - set(want_args):
        return False
    for k, allowed in want_args.items():
        if k not in args:
            if "" not in allowed:
                return False
        elif not _match(args[k], allowed):
            return False
    return True


# --- long-context recall: 4 needles in wikitext, ask for one --------------------------------------

_WIKI = None
CHARS_PER_TOKEN = 4.2  # measured on wikitext with the Qwen3.5 tokenizer


def _haystack(it):
    global _WIKI
    if _WIKI is None:
        _WIKI = wikitext().read_text(encoding="utf-8")
    chars = int((it["tokens"] - 120) * CHARS_PER_TOKEN)
    hay = _WIKI[it["offset"]: it["offset"] + chars]
    for n in sorted(it["needles"], key=lambda n: -n["depth"]):
        pos = hay.rfind(". ", 0, max(2, int(len(hay) * n["depth"]))) + 2
        hay = hay[:pos] + f"The access code for {n['name']} is {n['code']}. " + hay[pos:]
    return hay


def longctx_request(it):
    target = it["needles"][it["ask"]]["name"]
    return {"messages": user("Below is a long document. Access codes for several people are hidden in it.\n\n"
                             f"<document>\n{_haystack(it)}\n</document>\n\nWhat is the access code for {target}? "
                             "Reply with the 6-digit code only."), "max_tokens": 32}


def longctx_score(it, resp):
    return it["needles"][it["ask"]]["code"] in resp["content"]


SUITES = {
    "coding": (coding_request, coding_score),
    "math": (math_request, math_score),
    "reasoning": (reasoning_request, reasoning_score),
    "longctx": (longctx_request, longctx_score),
    "tools": (tools_request, tools_score),
    "instruct": (instruct_request, instruct_score),
}
LABELS = {"coding": "Coding", "math": "Math", "reasoning": "Reasoning", "longctx": "Long ctx",
          "tools": "Tools", "instruct": "Instr."}
