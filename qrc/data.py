"""Download the source benchmarks once and freeze fixed subsets into data/*.jsonl."""
import gzip
import io
import json
import random
import zipfile

import requests

from .config import CACHE, DATA

SEED = 1234
GORILLA = "https://raw.githubusercontent.com/ShishirPatil/gorilla/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval/data"
SOURCES = {
    "humaneval": "https://raw.githubusercontent.com/openai/human-eval/b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz",
    "gsm8k": "https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl",
    "bbh": "https://raw.githubusercontent.com/suzgunmirac/BIG-Bench-Hard/9ee07bd481feebf959a6b59d61ea57bdcf30964d/bbh/{task}.json",
    "ifeval": "https://raw.githubusercontent.com/google-research/google-research/4f8b1d34ffe4f6440b4ed5a14af16b22699e8546/instruction_following_eval/data/input_data.jsonl",
    "wikitext": "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip",
}
BBH_TASKS = ["boolean_expressions", "date_understanding", "logical_deduction_five_objects",
             "tracking_shuffled_objects_five_objects", "multistep_arithmetic_two", "web_of_lies"]
SIZES = {"coding": 80, "math": 120, "reasoning_per_task": 20, "instruct": 80, "tools_per_split": 40}
LONGCTX_LENGTHS = [4096, 8192, 16384]
LONGCTX_PER_LENGTH = 12
NAMES = ["Amara", "Bastian", "Chiara", "Dmitri", "Esme", "Farid", "Greta", "Hiro", "Ines", "Jonas",
         "Kalani", "Lucia", "Mateo", "Nadia", "Oskar", "Priya", "Quentin", "Rosa", "Soren", "Talia"]


def get(url: str) -> bytes:
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    return r.content


def write(name: str, rows: list):
    DATA.mkdir(exist_ok=True)
    with open(DATA / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{name}: {len(rows)} items")


def wikitext():
    target = CACHE / "wikitext-2-raw" / "wiki.test.raw"
    if not target.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        zipfile.ZipFile(io.BytesIO(get(SOURCES["wikitext"]))).extractall(CACHE)
    return target


def fetch():
    rng = random.Random(SEED)

    he = [json.loads(l) for l in gzip.decompress(get(SOURCES["humaneval"])).decode().splitlines() if l.strip()]
    write("coding", [{k: p[k] for k in ("task_id", "prompt", "entry_point", "test")}
                     for p in sorted(rng.sample(he, SIZES["coding"]), key=lambda p: int(p["task_id"].split("/")[1]))])

    gsm = [json.loads(l) for l in get(SOURCES["gsm8k"]).decode().splitlines() if l.strip()]
    idx = sorted(rng.sample(range(len(gsm)), SIZES["math"]))
    write("math", [{"id": f"gsm8k/{i}", "question": gsm[i]["question"],
                    "answer": gsm[i]["answer"].split("####")[-1].strip().replace(",", "")} for i in idx])

    rows = []
    for task in BBH_TASKS:
        ex = json.loads(get(SOURCES["bbh"].format(task=task)))["examples"]
        for i in sorted(rng.sample(range(len(ex)), SIZES["reasoning_per_task"])):
            rows.append({"id": f"bbh/{task}/{i}", "task": task, "input": ex[i]["input"], "target": ex[i]["target"]})
    write("reasoning", rows)

    ife = [json.loads(l) for l in get(SOURCES["ifeval"]).decode().splitlines() if l.strip()]
    ife = [r for r in ife if "language:response_language" not in r["instruction_id_list"]]
    write("instruct", sorted(rng.sample(ife, SIZES["instruct"]), key=lambda r: r["key"]))

    rows = []
    for split in ("simple_python", "multiple"):
        qs = [json.loads(l) for l in get(f"{GORILLA}/BFCL_v4_{split}.json").decode().splitlines() if l.strip()]
        ans = {a["id"]: a["ground_truth"] for a in
               (json.loads(l) for l in get(f"{GORILLA}/possible_answer/BFCL_v4_{split}.json").decode().splitlines() if l.strip())}
        for q in sorted(rng.sample(qs, SIZES["tools_per_split"]), key=lambda q: int(q["id"].rsplit("_", 1)[1])):
            rows.append({"id": q["id"], "messages": q["question"][0], "functions": q["function"], "answer": ans[q["id"]]})
    write("tools", rows)

    text_len = len(wikitext().read_text(encoding="utf-8"))
    rows = []
    for length in LONGCTX_LENGTHS:
        for i in range(LONGCTX_PER_LENGTH):
            names = rng.sample(NAMES, 4)
            rows.append({
                "id": f"longctx/{length}/{i}", "tokens": length,
                "offset": rng.randrange(0, text_len - length * 6),
                "needles": [{"name": n, "code": str(rng.randrange(100000, 999999)), "depth": round(rng.random(), 3)}
                            for n in names],
                "ask": rng.randrange(4),
            })
    write("longctx", rows)
