import csv
import json
from pathlib import Path

from .config import REPORTS, RESULTS, ROOT, Model, all_models
from .suites import LABELS

BUDGETS_GB = [6, 8, 12, 16, 24]
HEADROOM_MIB = 512  # desktop, browser and driver overhead on a card that also drives a display
NOISE = 1.0  # points of overall retention treated as a tie when picking the recommended quant
START, END = "<!-- report:start -->", "<!-- report:end -->"


def _load(d: Path) -> dict:
    return {json.loads(f.read_text())["quant"]: json.loads(f.read_text()) for f in sorted(d.glob("*.json"))}


def collect(m: Model) -> dict:
    quality = _load(m.quality_dir())
    speed_root = RESULTS / m.slug / "speed"
    speed = {d.name: _load(d) for d in sorted(speed_root.iterdir())} if speed_root.exists() else {}
    return {"quality": quality, "speed": speed}


def _items(m: Model, quant: str) -> dict:
    out = {}
    for f in (m.quality_dir() / "items" / quant).glob("*.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            out[(f.stem, r["id"])] = r["ok"]
    return out


def table_rows(m: Model, data: dict) -> list[dict]:
    q = data["quality"]
    ref = q.get(m.reference)
    if not ref:
        return []
    ref_items = _items(m, m.reference)
    rows = []
    for quant in m.quants:
        r = q.get(quant)
        if not r or "tasks" not in r:
            continue
        row = {"quant": quant, "size_gb": r.get("size_gb"), "reference": quant == m.reference,
               "kld": (r.get("kld") or {}).get("kld_mean"), "top1": (r.get("kld") or {}).get("same_top_p"),
               "ppl": (r.get("kld") or {}).get("ppl")}
        ret = []
        for s in LABELS:
            if s in r["tasks"] and s in ref["tasks"]:
                row[s] = r["tasks"][s]["score"]
                base = ref["tasks"][s]["score"]
                row[f"{s}_ret"] = 100 * row[s] / base if base else None
                if base:
                    ret.append(row[f"{s}_ret"])
        row["overall"] = sum(ret) / len(ret) if ret else None
        rets = [s for s in LABELS if row.get(f"{s}_ret") is not None]
        row["worst"] = min(rets, key=lambda s: row[f"{s}_ret"]) if rets else None
        items = _items(m, quant)
        shared = [k for k in items if k in ref_items]
        row["flips"] = 100 * sum(items[k] != ref_items[k] for k in shared) / len(shared) if shared else None
        for gpu_slug, sp in data["speed"].items():
            s = sp.get(quant, {})
            v = s.get("vram", {})
            row.setdefault("speed", {})[gpu_slug] = {
                "gpu": s.get("gpu", {}).get("name", gpu_slug),
                "tg": s.get("bench", {}).get("tg128"), "pp": s.get("bench", {}).get("pp512"),
                "ngl": s.get("bench", {}).get("ngl"),
                "vram8k": v.get("8192", {}).get("total_mib") if v.get("8192", {}).get("fits") else None,
                "vram32k": v.get("32768", {}).get("total_mib") if v.get("32768", {}).get("fits") else None,
            }
        rows.append(row)
    return rows


def _vram(row) -> float | None:
    vals = [s["vram8k"] for s in row.get("speed", {}).values() if s.get("vram8k")]
    return min(vals) if vals else None


def _tg(row):
    for s in row.get("speed", {}).values():
        if s.get("tg"):
            return s["tg"], s["gpu"]
    return None, None


def pick(rows: list, budget_gb: int):
    fits = [r for r in rows if _vram(r) and _vram(r) + HEADROOM_MIB <= budget_gb * 1024 and r["overall"]]
    if not fits:
        return None
    best = max(r["overall"] for r in fits)
    return min((r for r in fits if r["overall"] >= best - NOISE), key=lambda r: r["size_gb"])


def falloff(rows: list):
    """Largest quant that keeps under 95% overall, or under 85% on any one suite."""
    for r in sorted(rows, key=lambda r: -r["size_gb"]):
        if r["reference"] or r["overall"] is None:
            continue
        if r["overall"] < 95 or r[f"{r['worst']}_ret"] < 85:
            return r, r["worst"]
    return None, None


def verdict(rows: list) -> str:
    parts = []
    for b in (6, 8, 12):
        p = pick(rows, b)
        if p:
            parts.append(f"on {b} GB use {p['quant']}")
    r, worst = falloff(rows)
    if r:
        parts.append(f"quality drops at {r['quant']} ({LABELS[worst].lower()} hit hardest)")
    if not parts:
        return "Pending."
    text = "; ".join(parts)
    return text[0].upper() + text[1:] + "."


def _f(v, fmt="{:.0f}", none="—"):
    return none if v is None else fmt.format(v)


def model_page(m: Model, rows: list, data: dict) -> str:
    ref = data["quality"][m.reference]
    gpus = {g: s["gpu"] for r in rows for g, s in r.get("speed", {}).items()}
    env = ref.get("tasks_env", {})
    lines = [f"# {m.name}", "",
             " · ".join(x for x in (f"Released {m.released}", m.params, m.license) if x)
             + f" · GGUFs from [{m.repo}](https://huggingface.co/{m.repo})", "",
             f"**Verdict:** {verdict(rows)}", ""]
    if m.notes:
        lines += [m.notes, ""]
    if (RESULTS / m.slug / "README.md").exists():
        lines += [f"[Run provenance and limitations](../results/{m.slug}/README.md)", ""]
    head = ["Quant", "GB", "VRAM 8k", "VRAM 32k"]
    for g in gpus.values():
        head += [f"tok/s {g}", f"prefill {g}"]
    head += ["KLD", "Top-1 same"] + [LABELS[s] for s in LABELS] + ["Overall", "Worst", "Flips"]
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        sp = r.get("speed", {})
        any_sp = next(iter(sp.values()), {})
        cells = [f"**{r['quant']}**" if r["reference"] else r["quant"], _f(r["size_gb"], "{:.2f}"),
                 _f(any_sp.get("vram8k") and any_sp["vram8k"] / 1024, "{:.1f} GB"),
                 _f(any_sp.get("vram32k") and any_sp["vram32k"] / 1024, "{:.1f} GB")]
        for g in gpus:
            s = sp.get(g, {})
            partial = s.get("ngl") not in (None, 99)
            cells += [_f(s.get("tg")) + ("*" if partial else ""), _f(s.get("pp"))]
        if r["reference"]:
            cells += ["0", "100%"] + [_f(r.get(s), "{:.0f}") for s in LABELS] + ["ref", "—", "—"]
        else:
            cells += [_f(r["kld"], "{:.3f}"), _f(r["top1"], "{:.1f}%")]
            cells += [_f(r.get(f"{s}_ret"), "{:.0f}%") for s in LABELS]
            worst = f"{LABELS[r['worst']]} {r[r['worst'] + '_ret']:.0f}%" if r["worst"] else "—"
            cells += [_f(r["overall"], "{:.1f}%"), worst, _f(r["flips"], "{:.1f}%")]
        lines.append("| " + " | ".join(cells) + " |")
    n = {s: ref["tasks"][s]["n"] for s in LABELS if s in ref["tasks"]}
    lines += ["",
              f"The {m.reference} row shows raw scores (% correct). Every other row is the % of the {m.reference} "
              "score it keeps. Overall is the mean across suites; Worst is the suite that lost the most. "
              f"Flips is the share of items whose pass/fail differs from {m.reference}, which shows damage "
              "that averages hide. With "
              f"{min(n.values())}–{max(n.values())} items per suite, gaps under ~5 points on one suite are noise.",
              "",
              f"Quality measured on {env.get('gpu', '?')} with llama.cpp {env.get('llama_cpp', '?')}; KLD over "
              f"{ref.get('kld_env', {}).get('chunks', '?')}×512 tokens of wikitext-2 against {m.reference}. "
              "VRAM is llama.cpp's own CUDA buffer total (weights + KV + compute) with every layer on the GPU. "
              "\\* = didn't fit on that card, so some layers ran on the CPU.", ""]
    return "\n".join(lines)


def build():
    REPORTS.mkdir(exist_ok=True)
    summary, csv_rows = [], []
    for m in sorted(all_models(), key=lambda m: m.released, reverse=True):
        data = collect(m)
        rows = table_rows(m, data)
        if not rows:
            continue
        (REPORTS / f"{m.slug}.md").write_text(model_page(m, rows, data), encoding="utf-8")
        picks = [pick(rows, b) for b in BUDGETS_GB]
        r, worst = falloff(rows)
        summary.append(f"| [{m.name}](reports/{m.slug}.md) | {m.released} | {m.params} | "
                       + " | ".join(p["quant"] if p else "—" for p in picks)
                       + f" | {r['quant'] if r else 'none tested'} |")
        for row in rows:
            tg, g = _tg(row)
            csv_rows.append({"model": m.name, "released": m.released, "quant": row["quant"], "size_gb": row["size_gb"],
                             "vram_8k_mib": _vram(row), "tg128": tg, "speed_gpu": g, "kld": row["kld"],
                             "same_top1_pct": row["top1"], **{s: row.get(s) for s in LABELS},
                             "overall_retained_pct": None if row["reference"] else row["overall"],
                             "flips_pct": row["flips"]})
    head = ["| Model | Released | Params | " + " | ".join(f"{b} GB" for b in BUDGETS_GB) + " | Quality drops at |",
            "|" + "---|" * (4 + len(BUDGETS_GB))]
    block = "\n".join([START, *(head + summary if summary else ["_First model in progress._"]), END])
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    pre, rest = text.split(START, 1)
    readme.write_text(pre + block + rest.split(END, 1)[1], encoding="utf-8")
    if csv_rows:
        with open(RESULTS / "summary.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
            w.writeheader()
            w.writerows(csv_rows)
    print(f"report: {len(summary)} models")
