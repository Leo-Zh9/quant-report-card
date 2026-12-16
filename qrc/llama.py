import json
import os
import re
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import requests

from .config import CACHE, exe

PORT = int(os.environ.get("QRC_PORT", "8091"))
URL = f"http://127.0.0.1:{PORT}"
CPU = os.environ.get("QRC_DEVICE") == "cpu"  # smoke tests without touching the GPU


class LoadError(RuntimeError):
    pass


@contextmanager
def server(model_path: Path, log_path: Path, ctx: int, parallel: int = 1, full_offload: bool = False,
           extra: list | None = None, timeout: int = 600):
    """Run llama-server for the duration of the block. full_offload forces every layer onto the GPU
    (and fails if it doesn't fit); otherwise --fit places as many layers as free VRAM allows."""
    args = [exe("llama-server"), "-m", str(model_path), "--port", str(PORT), "-c", str(ctx),
            "-np", str(parallel), "-fa", "on", "--no-webui", "--metrics"]
    if CPU:
        args += ["-dev", "none", "-ngl", "0"]
    elif full_offload:
        args += ["-ngl", "99", "-fit", "off"]
    else:
        args += ["-fit", "on", "-fitc", str(ctx)]
    if parallel > 1:
        args += ["-kvu"]
    args += extra or []
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
    try:
        start = time.time()
        while True:
            if proc.poll() is not None:
                raise LoadError(f"llama-server exited ({proc.returncode}), see {log_path}")
            try:
                if requests.get(f"{URL}/health", timeout=2).status_code == 200:
                    break
            except requests.RequestException:
                pass
            if time.time() - start > timeout:
                raise LoadError(f"llama-server not ready after {timeout}s")
            time.sleep(1)
        yield proc
    finally:
        proc.terminate()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()


def parse_buffers(log_text: str) -> dict:
    """Sum the CUDA0 buffers llama.cpp reports at load: weights, KV/recurrent state and compute."""
    bufs = {}
    for kind, mib in re.findall(r"CUDA0 ([\w ]+?) buffer size =\s*([\d.]+) MiB", log_text):
        bufs[kind] = bufs.get(kind, 0.0) + float(mib)
    layers = re.search(r"offloaded (\d+)/(\d+) layers to GPU", log_text)
    return {"buffers_mib": bufs, "total_mib": round(sum(bufs.values()), 1),
            "layers_on_gpu": f"{layers.group(1)}/{layers.group(2)}" if layers else None}


def require_gpu():
    """Fail loudly if llama.cpp can't see a CUDA device. Otherwise everything silently runs on the CPU."""
    if CPU:
        return
    out = subprocess.run([exe("llama-server"), "--list-devices"], capture_output=True, text=True,
                         encoding="utf-8", errors="replace")
    if "CUDA" not in out.stdout + out.stderr:
        raise RuntimeError("llama.cpp sees no CUDA device:\n" + (out.stdout + out.stderr)[-3000:])


def measure_vram(model_path: Path, log_dir: Path, ctx: int, extra: list | None = None) -> dict:
    log_path = log_dir / f"vram-{ctx}.log"
    extra = (extra or []) + ["-lv", "4"]  # llama-server hides the per-buffer load lines below verbosity 4
    try:
        with server(model_path, log_path, ctx=ctx, full_offload=True, extra=extra):
            pass
    except LoadError as e:
        return {"fits": False, "error": str(e), **parse_buffers(log_path.read_text(errors="replace"))}
    res = parse_buffers(log_path.read_text(errors="replace"))
    if not res["total_mib"]:
        raise RuntimeError(f"no CUDA0 buffer sizes in {log_path}; the log format may have changed")
    return {"fits": True, **res}


def bench(model_path: Path, reps: int = 3) -> dict:
    """llama-bench pp512 / tg128. Steps the GPU layer count down until it fits."""
    for ngl in (99, 32, 28, 24, 20, 16, 12, 8):
        out = subprocess.run([exe("llama-bench"), "-m", str(model_path), "-ngl", str(ngl), "-fa", "1",
                              "-p", "512", "-n", "128", "-r", str(reps), "-o", "json"],
                             capture_output=True, text=True, encoding="utf-8", errors="replace")
        if out.returncode != 0:
            continue
        try:
            rows = json.loads(out.stdout)
        except json.JSONDecodeError:
            continue
        res = {"ngl": ngl}
        for r in rows:
            key = f"pp{r['n_prompt']}" if r["n_prompt"] else f"tg{r['n_gen']}"
            res[key] = round(r["avg_ts"], 1)
            res[f"{key}_sd"] = round(r["stddev_ts"], 1)
        return res
    raise RuntimeError(f"llama-bench failed for {model_path}: {out.stderr[-2000:]}")


WIKI = CACHE / "wikitext-2-raw" / "wiki.test.raw"


def _num(pattern: str, text: str):
    m = re.search(pattern, text)
    return float(m.group(1)) if m else None


def kld(model_path: Path, base_logits: Path, log_path: Path, chunks: int, make_base: bool = False) -> dict:
    args = [exe("llama-perplexity"), "-m", str(model_path), "-f", str(WIKI), "-c", "512",
            "--chunks", str(chunks), "-fa", "on", "--kl-divergence-base", str(base_logits)]
    args += ["-dev", "none", "-ngl", "0"] if CPU else ["-fit", "on"]
    if not make_base:
        args.append("--kl-divergence")
    out = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(out.stdout + out.stderr, encoding="utf-8")
    if out.returncode != 0:
        raise RuntimeError(f"llama-perplexity failed, see {log_path}")
    t = out.stdout + out.stderr
    if make_base:
        return {"ppl": _num(r"Final estimate: PPL = ([\d.]+)", t)}
    return {
        "ppl": _num(r"Mean PPL\(Q\)\s*:\s*([\d.]+)", t),
        "ppl_ratio": _num(r"Mean PPL\(Q\)/PPL\(base\)\s*:\s*([\d.]+)", t),
        "kld_mean": _num(r"Mean\s+KLD:\s*([\d.]+)", t),
        "kld_p99": _num(r"99\.0%\s+KLD:\s*([\d.]+)", t),
        "kld_max": _num(r"Maximum KLD:\s*([\d.]+)", t),
        "same_top_p": _num(r"Same top p:\s*([\d.]+)", t),
    }
