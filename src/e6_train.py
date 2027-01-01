"""E6 (EXPERIMENT_PLAN.md section 10): two-class runs that score a group the model never saw.
python src/e6_train.py [--models --seeds --folds] [--epochs 1 --out results/smoke_e6]"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import analyze
import data
import train
from models import NAMES

# run -> (lower class, higher class). Stages for the first four; C1 severity bands 1=low 2=middle 3=high for the rest
PAIRS = {"2v3": (2, 3), "3v4": (3, 4), "1v2": (1, 2), "1v4": (1, 4), "LvM": (1, 2), "MvH": (2, 3)}
BANDS = ("LvM", "MvH")
RAW = "results/raw_addendum"
RAW_LOWRES = "results/raw_lowres"  # E7b, plan section 11.3


def low_detail(X, size=56, batch=64):
    """E7b: area-average to size x size, then bilinear back. uint8 in, uint8 out; X is not changed."""
    f = torch.nn.functional
    return torch.cat([f.interpolate(f.interpolate(x.float(), size=(size, size), mode="area"), size=x.shape[-2:],
                                    mode="bilinear", align_corners=False).round().clamp(0, 255).byte()
                      for x in X.split(batch)])


def severity(m, model):
    """Out-of-fold E2 severity averaged over 5 seeds of the two OTHER models, in manifest order."""
    _, root, n = analyze.context()
    q = [analyze.load_oof(root, o, "E2", "reg", s, n).set_index("path").q.loc[m.path].to_numpy()
         for o in NAMES if o != model for s in range(5)]
    assert len(q) == 10
    return np.mean(q, axis=0)


def bands(stage, q):
    """Equal thirds of the stage 2 and 4 images by severity; 0 = not used."""
    g = np.zeros(len(stage), int)
    use = np.where((stage == 2) | (stage == 4))[0]
    for k, part in enumerate(np.array_split(use[np.argsort(q[use], kind="stable")], 3), 1):
        g[part] = k
    return g


def groups(m, model, pair):
    stage = m.stage.to_numpy()
    return bands(stage, severity(m, model)) if pair in BANDS else stage


def split(m, g, pair, fold):
    fold_ = m.fold.to_numpy()
    return np.where((fold_ != fold) & np.isin(g, PAIRS[pair]))[0], np.where((fold_ == fold) & (g > 0))[0]


@torch.no_grad()
def log_odds(net, X, idx, batch=64):
    """Logit(higher class) - logit(lower class): same order as the softmax, without saturation ties."""
    net.eval()
    z = torch.cat([net(X[idx[i:i + batch]].float() / 255) for i in range(0, len(idx), batch)]).double()
    return (z[:, 1] - z[:, 0]).cpu().numpy()


def run_one(X, m, name, pair, seed, fold, epochs, out, t):
    stem = out / name / f"{pair}_s{seed}_f{fold}"
    csv = stem.with_suffix(".csv")
    if csv.exists():
        if json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))["epochs"] != epochs:
            raise RuntimeError(f"{csv} was made with another number of epochs")
        return
    t0 = time.time()
    g = groups(m, name, pair)
    tr, te = split(m, g, pair, fold)
    y = np.where(g == PAIRS[pair][1], 2, 1).astype(np.int64)  # Windows default is int32
    net, losses = train.fit(name, "cls", X, y, tr, seed, epochs, t, n_classes=2)
    r = m.loc[te, ["path", "stage", "group_id", "fold"]].copy()
    r["group"] = g[te]
    r["score"] = log_odds(net, X, te)
    if not np.isfinite(r.score).all():
        raise RuntimeError("non-finite scores")
    csv.parent.mkdir(parents=True, exist_ok=True)
    stem.with_suffix(".json").write_text(json.dumps({
        "model": name, "pair": pair, "seed": seed, "fold": fold, "epochs": epochs,
        "n_train": {int(k): int((g[tr] == k).sum()) for k in np.unique(g[tr])}, "n_test": len(te),
        "train_loss": losses, "seconds": round(time.time() - t0, 1), "config": t, "torch": torch.__version__},
        indent=1), encoding="utf-8")
    tmp = csv.with_suffix(".tmp")
    r.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(csv)
    print(f"{name} {pair} s{seed} f{fold}: loss {losses[-1]:.3f}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    cfg = data.load_config()
    a = argparse.ArgumentParser()
    a.add_argument("--models", nargs="+", default=list(NAMES), choices=NAMES)
    a.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    a.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    a.add_argument("--epochs", type=int, help="smoke runs only")
    a.add_argument("--lowres", action="store_true", help="E7b: train and test on images without fine detail")
    a.add_argument("--out")
    a = a.parse_args()
    home = RAW_LOWRES if a.lowres else RAW
    a.out = a.out or home
    if Path(a.out) in (Path(RAW), Path(RAW_LOWRES)) and Path(a.out) != Path(home):
        raise SystemExit(f"{a.out} holds the other image version")
    if (a.epochs is None) != (Path(a.out) == Path(home)):
        raise SystemExit(f"{home} takes only the locked epochs; smoke runs need --epochs and another --out")
    m = train.load_manifest(cfg)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    X = torch.from_numpy(np.stack([data.read_rgb(p) for p in m.path])).permute(0, 3, 1, 2).contiguous().to(dev)
    if a.lowres:
        X = low_detail(X)
    for seed in a.seeds:
        for name in a.models:
            for pair in PAIRS:
                for fold in a.folds:
                    run_one(X, m, name, pair, seed, fold, a.epochs or cfg["train"]["epochs"][name],
                            data.ROOT / a.out, cfg["train"])
