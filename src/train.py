"""Fine-tune ImageNet-pretrained MobileNetV3-Small on CPU.

python -m src.train --epochs 3 [--subset 4000]
"""

import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

from .data import Crack, load_split
from .model import _MEAN, _STD, SIZE, build, eval_tf

train_tf = transforms.Compose(
    [
        transforms.Resize((SIZE, SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize(_MEAN, _STD),
    ]
)


def accuracy(model, dl):
    model.eval()
    ok = n = 0
    with torch.no_grad():
        for x, y in dl:
            ok += (model(x).argmax(1) == y).sum().item()
            n += len(y)
    return ok / n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--subset", type=int, default=0, help="stratified train-set size cap (0 = all)")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="weights/crack_mobilenetv3s.pt")
    a = ap.parse_args()
    torch.manual_seed(0)
    random.seed(0)
    s = load_split()
    tr = s["train"]
    if a.subset:
        random.shuffle(tr)
        tr = [i for y in (0, 1) for i in [t for t in tr if t[1] == y][: a.subset // 2]]

    def mk(items, tf, sh):
        return DataLoader(
            Crack(items, tf), batch_size=a.bs, shuffle=sh, num_workers=a.workers, persistent_workers=True
        )

    dtr, dva = mk(tr, train_tf, True), mk(s["val"], eval_tf, False)
    m = build(pretrained=True)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(dtr))
    best, t0, log = 0, time.time(), []
    for ep in range(a.epochs):
        m.train()
        for i, (x, y) in enumerate(dtr):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(m(x), y)
            loss.backward()
            opt.step()
            sched.step()
            if i % 50 == 0:
                print(f"ep{ep} it{i}/{len(dtr)} loss {loss.item():.4f} t={time.time() - t0:.0f}s", flush=True)
        va = accuracy(m, dva)
        log.append({"epoch": ep + 1, "val_acc": va, "elapsed_s": round(time.time() - t0)})
        print(log[-1], flush=True)
        if va >= best:  # model selection on val only; test is untouched
            best = va
            Path(a.out).parent.mkdir(exist_ok=True)
            torch.save(m.state_dict(), a.out)
    Path("results").mkdir(exist_ok=True)
    Path("results/train_log.json").write_text(
        json.dumps(
            {"train_images": len(tr), "val_images": len(s["val"]), "epochs": a.epochs, "log": log}, indent=1
        )
    )
