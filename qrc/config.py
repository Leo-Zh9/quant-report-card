import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CACHE = DATA / "cache"
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"
MODEL_CONFIGS = ROOT / "models"

LLAMA_DIR = Path(os.environ.get("QRC_LLAMA_DIR", "D:/tools/llama.cpp/b13350"))
MODELS_DIR = Path(os.environ.get("QRC_MODELS_DIR", "D:/models/gguf"))


def exe(name: str) -> str:
    suffix = ".exe" if os.name == "nt" else ""
    return str(LLAMA_DIR / f"{name}{suffix}")


def llama_build() -> str:
    out = subprocess.run([exe("llama-server"), "--version"], capture_output=True, text=True)
    m = re.search(r"build (\d+), commit (\w+)", out.stdout + out.stderr)
    return f"b{m.group(1)} ({m.group(2)})" if m else "unknown"


def gpu() -> dict:
    if os.environ.get("QRC_DEVICE") == "cpu":
        return {"name": "CPU", "vram_mib": 0, "driver": "", "slug": "cpu"}
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    )
    name, mem, driver = [s.strip() for s in out.stdout.splitlines()[0].split(",")]
    name = name.replace("NVIDIA GeForce ", "")
    return {"name": name, "vram_mib": int(mem), "driver": driver, "slug": slug(name)}


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "-", s.lower()).strip("-")


@dataclass
class Model:
    name: str
    slug: str
    repo: str
    released: str
    params: str
    reference: str
    quants: dict
    license: str = ""
    server_args: list = field(default_factory=list)
    chat_template_kwargs: dict = field(default_factory=dict)
    notes: str = ""

    @property
    def dir(self) -> Path:
        return MODELS_DIR / self.slug

    def path(self, quant: str) -> Path:
        name = self.quants[quant]
        if quant == self.reference and "BF16" in name:
            name = name.replace("BF16", "F16-from-BF16")
        return self.dir / name

    def quality_dir(self) -> Path:
        return RESULTS / self.slug / "quality"

    def speed_dir(self, gpu_slug: str) -> Path:
        return RESULTS / self.slug / "speed" / gpu_slug


def load_model(path_or_slug: str) -> Model:
    p = Path(path_or_slug)
    if not p.exists():
        p = MODEL_CONFIGS / f"{path_or_slug}.yaml"
    raw = yaml.safe_load(p.read_text())
    raw["released"] = str(raw["released"])
    return Model(**raw)


def all_models() -> list[Model]:
    return [load_model(str(p)) for p in sorted(MODEL_CONFIGS.glob("*.yaml"))]
