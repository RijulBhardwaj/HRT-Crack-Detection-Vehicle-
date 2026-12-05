"""Download (official Mendeley Data source), extract and split the dataset.

python -m src.data            # download + extract + write data/split.json
"""

import hashlib
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

import requests
from PIL import Image
from torch.utils.data import Dataset

URL = "https://data.mendeley.com/public-files/datasets/5y9wdsg2zt/files/8a70d8a5-bce9-4291-bab9-b48cfb3e87c3/file_downloaded"
SHA256 = "08d7dc505a4f5a0330cee2fa2a1ae4b5b4f98bcffd0549b774caf7959bb1f02f"
DATA = Path("data")
RAW = DATA / "raw"
LABELS = {"Negative": 0, "Positive": 1}


def download() -> Path:
    DATA.mkdir(exist_ok=True)
    rar = DATA / "crack.rar"
    if not rar.exists():
        with requests.get(URL, stream=True, timeout=60) as r, open(rar, "wb") as f:
            r.raise_for_status()
            shutil.copyfileobj(r.raw, f)
    h = hashlib.sha256(rar.read_bytes()).hexdigest()
    if h != SHA256:
        sys.exit(f"checksum mismatch: {h}")
    return rar


def extract(rar: Path) -> None:
    if RAW.exists():
        return
    RAW.mkdir()
    # bsdtar (built into Windows 10+/macOS) reads RAR; fall back to 7z / unrar.
    for cmd in (
        ["tar", "-xf", str(rar), "-C", str(RAW)],
        ["7z", "x", f"-o{RAW}", str(rar)],
        ["unrar", "x", str(rar), str(RAW)],
    ):
        if shutil.which(cmd[0]) and subprocess.run(cmd).returncode == 0 and any(RAW.rglob("*.jpg")):
            return
    shutil.rmtree(RAW)
    sys.exit("could not extract the .rar: install bsdtar, 7-Zip or unrar")


def make_split(seed: int = 0, frac=(0.7, 0.15, 0.15)) -> dict:
    """Stratified train/val/test split -> data/split.json (lists of [path, label])."""
    rng = random.Random(seed)
    out = {"train": [], "val": [], "test": []}
    for cls, y in LABELS.items():
        files = sorted(str(p) for p in (RAW / cls).glob("*.jpg"))
        rng.shuffle(files)
        a, b = int(frac[0] * len(files)), int((frac[0] + frac[1]) * len(files))
        for k, chunk in zip(out, (files[:a], files[a:b], files[b:]), strict=False):
            out[k] += [[p, y] for p in chunk]
    (DATA / "split.json").write_text(json.dumps(out))
    return out


def load_split() -> dict:
    return json.loads((DATA / "split.json").read_text())


class Crack(Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        return self.tf(Image.open(p).convert("RGB")), y


if __name__ == "__main__":
    extract(download())
    s = make_split()
    print({k: len(v) for k, v in s.items()})
