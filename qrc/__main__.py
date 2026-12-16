import argparse
import shutil
import zipfile
from pathlib import Path

from . import data, report, run
from .config import ROOT, load_model


def main():
    ap = argparse.ArgumentParser(prog="qrc", description="GGUF quantization report card")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch-data", help="freeze the benchmark subsets into data/")
    for name in ("quality", "speed", "all"):
        p = sub.add_parser(name)
        p.add_argument("model", help="models/<slug>.yaml or just <slug>")
        p.add_argument("--quants", nargs="*")
        p.add_argument("--force", action="store_true")
        p.add_argument("--cleanup", action="store_true", help="delete each GGUF once it's measured")
        if name != "speed":
            p.add_argument("--suites", nargs="*")
            p.add_argument("--limit", type=int, help="first N items per suite (smoke tests)")
            p.add_argument("--chunks", type=int, default=run.KLD_CHUNKS)
    p = sub.add_parser("ingest", help="unpack a results zip from Kaggle into results/")
    p.add_argument("zip")
    sub.add_parser("report", help="regenerate README.md and reports/*.md from results/")
    a = ap.parse_args()

    if a.cmd == "fetch-data":
        data.fetch()
    elif a.cmd == "report":
        report.build()
    elif a.cmd == "ingest":
        with zipfile.ZipFile(a.zip) as z:
            names = [n for n in z.namelist() if n.startswith("results/") and "/logs/" not in n]
            for n in names:
                if not n.endswith("/"):
                    dest = ROOT / n
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(n) as src, open(dest, "wb") as out:
                        shutil.copyfileobj(src, out)
        print(f"ingested {len(names)} files")
        report.build()
    else:
        m = load_model(a.model)
        # speed first: it takes minutes and fails fast if a quant doesn't load
        if a.cmd in ("speed", "all"):
            run.speed(m, a.quants, a.force, a.cleanup and a.cmd == "speed")
        if a.cmd in ("quality", "all"):
            run.quality(m, a.quants, a.suites, a.force, a.cleanup, a.limit, a.chunks)
        report.build()


if __name__ == "__main__":
    main()
