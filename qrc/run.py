import json
import subprocess
import time
from datetime import date

from huggingface_hub import hf_hub_download

from . import llama
from .client import chat, run_all
from .config import Model, exe, gpu, llama_build
from .suites import SUITES, load

KLD_CHUNKS = 40
TASK_CTX = 32768
TASK_SLOTS = 4
VRAM_CTX = (8192, 32768)


def download(m: Model, quant: str):
    target = m.path(quant)
    if target.exists():
        return
    src = m.quants[quant]
    print(f"  downloading {src}", flush=True)
    hf_hub_download(m.repo, src, local_dir=m.dir)
    if target.name != src:
        # BF16 reference -> F16 copy: Turing GPUs (T4, RTX 20xx) have no BF16 math, and BF16 fits in
        # F16 exactly except for values below F16's normal range, which a model's weights don't use.
        print(f"  converting {src} -> {target.name}", flush=True)
        subprocess.run([exe("llama-quantize"), str(m.dir / src), str(target), "F16"], check=True,
                       capture_output=True)
        (m.dir / src).unlink()


def _record(path, base: dict):
    r = json.loads(path.read_text()) if path.exists() else {}
    r.update(base)
    return r


def _save(path, r):
    r["updated"] = str(date.today())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(r, indent=1))


def run_tasks(m: Model, quant: str, out_dir, suites: list, limit: int | None = None) -> dict:
    res = {}
    with llama.server(m.path(quant), out_dir / "logs" / f"{quant}-server.log", ctx=TASK_CTX,
                      parallel=TASK_SLOTS, extra=m.server_args):
        for name in suites:
            make, score = SUITES[name]
            items = load(name)[:limit]
            t0 = time.time()

            def one(it):
                req = make(it)
                try:
                    resp = chat(req["messages"], req["max_tokens"], req.get("tools"), m.chat_template_kwargs)
                    ok = bool(score(it, resp))
                except Exception as e:  # a failed request counts as a miss and is kept for inspection
                    resp, ok = {"content": f"ERROR: {e}", "tool_calls": []}, False
                item_id = it.get("id") or it.get("task_id") or it.get("key")
                return {"id": str(item_id), "ok": ok, "content": resp["content"][-1500:],
                        "tool_calls": resp.get("tool_calls"), "prompt_tokens": resp.get("prompt_tokens"),
                        "completion_tokens": resp.get("completion_tokens"), "finish": resp.get("finish_reason")}

            rows = run_all(one, items, 2 if name == "longctx" else TASK_SLOTS)
            (out_dir / "items" / quant).mkdir(parents=True, exist_ok=True)
            with open(out_dir / "items" / quant / f"{name}.jsonl", "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n_ok = sum(r["ok"] for r in rows)
            secs = time.time() - t0
            res[name] = {"score": round(100 * n_ok / len(rows), 2), "n": len(rows), "seconds": round(secs)}
            print(f"  {name:<10} {n_ok}/{len(rows)} = {res[name]['score']:.1f}%  ({secs:.0f}s)", flush=True)
    return res


def _order(m: Model, quants):
    order = [m.reference] + [q for q in m.quants if q != m.reference]
    return [q for q in order if not quants or q in quants]


def quality(m: Model, quants=None, suites=None, force=False, cleanup=False, limit=None, chunks=KLD_CHUNKS):
    """KL divergence vs the reference and the task suites. GPU-independent up to kernel noise."""
    llama.require_gpu()
    g, build = gpu(), llama_build()
    out = m.quality_dir()
    suites = suites or list(SUITES)
    base_logits = m.dir / f"kld-base-{chunks}.bin"
    for q in _order(m, quants):
        path = out / f"{q}.json"
        r = _record(path, {"model": m.name, "quant": q, "file": m.quants[q], "reference": q == m.reference})
        print(f"[quality {m.name} {q}]", flush=True)
        download(m, q)
        r["size_gb"] = round(m.path(q).stat().st_size / 1e9, 2)
        if force or "kld" not in r:
            if q != m.reference and not base_logits.exists():
                raise RuntimeError(f"run the reference ({m.reference}) first: {base_logits} is missing")
            r["kld"] = llama.kld(m.path(q), base_logits, out / "logs" / q / "kld.log", chunks,
                                 make_base=q == m.reference)
            r["kld_env"] = {"gpu": g["name"], "llama_cpp": build, "chunks": chunks}
            print(f"  kld {r['kld']}", flush=True)
            _save(path, r)
        todo = [s for s in suites if force or s not in r.get("tasks", {})]
        if todo:
            r.setdefault("tasks", {}).update(run_tasks(m, q, out, todo, limit))
            r["tasks_env"] = {"gpu": g["name"], "llama_cpp": build}
            _save(path, r)
        if cleanup and q != m.reference:
            m.path(q).unlink(missing_ok=True)
    return out


def speed(m: Model, quants=None, force=False, cleanup=False):
    """VRAM at fixed contexts (llama.cpp's own buffer accounting) and llama-bench throughput."""
    llama.require_gpu()
    g, build = gpu(), llama_build()
    out = m.speed_dir(g["slug"])
    for q in _order(m, quants):
        path = out / f"{q}.json"
        r = _record(path, {"model": m.name, "quant": q, "gpu": g, "llama_cpp": build})
        print(f"[speed {m.name} {q} on {g['name']}]", flush=True)
        download(m, q)
        if force or "vram" not in r:
            r["vram"] = {str(c): llama.measure_vram(m.path(q), out / "logs" / q, c, m.server_args) for c in VRAM_CTX}
            print(f"  vram {[r['vram'][str(c)].get('total_mib') for c in VRAM_CTX]} MiB", flush=True)
            _save(path, r)
        if force or "bench" not in r:
            r["bench"] = llama.bench(m.path(q))
            print(f"  bench {r['bench']}", flush=True)
            _save(path, r)
        if cleanup and q != m.reference:
            m.path(q).unlink(missing_ok=True)
    return out
