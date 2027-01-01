"""Train one run = model x experiment x task x seed x fold and save per-image scores.

python src/train.py --models resnet18 --exps E1 E2 --seeds 0 --folds 0 --epochs 1 --out results/smoke
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch

import data
from models import NAMES, Net

E4_N2, E4_N4 = 56, 144  # 28:72, locked in EXPERIMENT_PLAN.md
E5_RATES = (10, 20, 30, 40)
# experiment -> (tasks, stage hidden from regression training)
EXPS = {"E1": (("cls",), None), "E2": (("reg",), 3), "E3": (("reg",), 2),
        "E4a": (("cls", "reg"), 3), "E4b": (("cls", "reg"), 3),
        **{f"E5_{r}": (("cls", "reg"), 3) for r in E5_RATES}}


def load_manifest(cfg):
    m = pd.read_csv(data.ROOT / cfg["paths"]["manifest"], encoding="utf-8-sig")
    return m[~m.exclude].reset_index(drop=True)


def make_labels(m, exp, seed):
    """Label per image for this experiment; 0 = not part of the experiment.
    Drawn once per seed over the whole data set, so all models and folds share it."""
    y = m.stage.to_numpy().copy()
    rng = np.random.default_rng(1000 + seed)
    pick = lambda s, n: rng.choice(np.where(m.stage == s)[0], n, replace=False)
    if exp in ("E4a", "E4b"):
        moved = np.r_[pick(2, E4_N2), pick(4, E4_N4)]  # same images in both arms
        real3 = pick(3, E4_N2 + E4_N4)
        y[m.stage == 3] = 0
        y[moved] = 3 if exp == "E4a" else 0
        if exp == "E4b":
            y[real3] = 3
    elif exp.startswith("E5_"):
        rate = int(exp[3:]) / 100
        three = pick(3, round(rate * (m.stage == 3).sum()))
        four = pick(4, round(rate * (m.stage == 4).sum()))
        y[three], y[four] = 4, 3
    return y


def split(m, y, exp, task, fold):
    """Training and test row indices. Every test-fold image is scored."""
    train = (m.fold != fold) & (y > 0)
    if task == "reg":
        train &= y != EXPS[exp][1]
    return np.where(train)[0], np.where(m.fold == fold)[0]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def augment(x, g):
    """Per-image flips and 90-degree rotations. No colour change: colour carries stage."""
    f = torch.randint(0, 2, (len(x), 2), generator=g).bool()
    r = torch.randint(0, 4, (len(x),), generator=g)
    out = []
    for im, (h, v), k in zip(x, f.tolist(), r.tolist()):
        dims = [2] * h + [1] * v
        out.append(torch.rot90(im.flip(dims) if dims else im, k, (1, 2)))
    return torch.stack(out)


@torch.no_grad()
def predict(net, X, idx, task, batch=64):
    net.eval()
    out = torch.cat([net(X[idx[i:i + batch]].float() / 255) for i in range(0, len(idx), batch)]).float()
    return (out.softmax(1) if task == "cls" else out).cpu().numpy()


def fit(name, task, X, y, train_idx, seed, epochs, t, on_epoch=None, n_classes=4):
    """X: uint8 images (N,3,H,W) on the training device; y: labels 1..n_classes."""
    set_seed(seed)
    dev = X.device
    net = Net(name, n_classes if task == "cls" else 1, t["dropout"]).to(dev)
    if task == "reg":  # start from the training mean instead of 0
        torch.nn.init.constant_(net.head.bias, float(np.mean(y[train_idx])))
    opt = torch.optim.AdamW(net.param_groups(t["lr_backbone"], t["lr_head"]), weight_decay=t["weight_decay"])
    bs = t["batch_size"]
    steps = len(train_idx) // bs  # the incomplete last batch is dropped; images are reshuffled each epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [t["lr_backbone"], t["lr_head"]], total_steps=epochs * steps)
    amp = bool(t["amp"]) and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=1024)
    loss_fn = (torch.nn.CrossEntropyLoss(label_smoothing=t["label_smoothing"]) if task == "cls"
               else torch.nn.MSELoss())
    target = torch.as_tensor(y, device=dev)
    g = torch.Generator().manual_seed(seed)
    losses = []
    for ep in range(epochs):
        net.train()
        order = torch.as_tensor(train_idx)[torch.randperm(len(train_idx), generator=g)]
        total = 0.0
        for i in range(steps):
            b = order[i * bs:(i + 1) * bs].to(dev)
            x = augment(X[b], g).float() / 255
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, enabled=amp):
                out = net(x)
            loss = (loss_fn(out.float(), target[b] - 1) if task == "cls"
                    else loss_fn(out.float().squeeze(1), target[b].float()))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        losses.append(total / steps)
        if not np.isfinite(losses[-1]):
            raise RuntimeError(f"non-finite loss at epoch {ep}")
        if on_epoch:
            on_epoch(ep, net)
    return net, losses


def run_one(X, m, name, exp, task, seed, fold, epochs, out_dir, t):
    stem = out_dir / name / f"{exp}_{task}_s{seed}_f{fold}"
    csv, meta = stem.with_suffix(".csv"), stem.with_suffix(".json")
    if csv.exists():
        done = json.loads(meta.read_text(encoding="utf-8"))["epochs"]
        if done != epochs:
            raise RuntimeError(f"{csv} was made with {done} epochs, not {epochs}")
        return False
    t0 = time.time()
    y = make_labels(m, exp, seed)
    tr, te = split(m, y, exp, task, fold)
    net, losses = fit(name, task, X, y, tr, seed, epochs, t)
    out = predict(net, X, te, task)
    if not np.isfinite(out).all():
        raise RuntimeError("non-finite predictions")
    r = m.loc[te, ["path", "stage", "group_id", "fold"]].copy()
    r["label"] = y[te]
    for k, c in enumerate(["p1", "p2", "p3", "p4"] if task == "cls" else ["q"]):
        r[c] = out[:, k]
    csv.parent.mkdir(parents=True, exist_ok=True)
    import torchvision
    import ultralytics
    meta.write_text(json.dumps({
        "model": name, "exp": exp, "task": task, "seed": seed, "fold": fold, "epochs": epochs,
        "n_train": {int(s): int((y[tr] == s).sum()) for s in np.unique(y[tr])}, "n_test": len(te),
        "train_loss": losses, "seconds": round(time.time() - t0, 1), "config": t,
        "versions": {"torch": torch.__version__, "torchvision": torchvision.__version__,
                     "ultralytics": ultralytics.__version__, "numpy": np.__version__},
    }, indent=1), encoding="utf-8")
    tmp = csv.with_suffix(".tmp")
    r.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(csv)  # the csv appears only when the run is complete
    print(f"{name} {exp} {task} s{seed} f{fold}: loss {losses[-1]:.3f}, {time.time() - t0:.0f}s", flush=True)
    return True


def main():
    cfg = data.load_config()
    a = argparse.ArgumentParser()
    a.add_argument("--models", nargs="+", default=list(NAMES), choices=NAMES)
    a.add_argument("--exps", nargs="+", default=["E1", "E2", "E3", "E4a", "E4b"], choices=list(EXPS))
    a.add_argument("--seeds", nargs="+", type=int, default=[0])
    a.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    a.add_argument("--epochs", type=int, help="smoke runs only; otherwise the locked value is used")
    a.add_argument("--out", default=cfg["paths"]["raw_results"])
    a = a.parse_args()
    locked = cfg["train"]["epochs"]
    if a.epochs is None and not locked:
        raise SystemExit("epochs is not locked in config.yaml yet; pass --epochs for a smoke run")
    out = data.ROOT / a.out
    if out == data.ROOT / cfg["paths"]["raw_results"] and a.epochs is not None:
        raise SystemExit("results/raw accepts only the locked number of epochs")
    m = load_manifest(cfg)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    X = torch.from_numpy(np.stack([data.read_rgb(p) for p in m.path])).permute(0, 3, 1, 2).contiguous().to(dev)
    for seed in a.seeds:
        for name in a.models:
            for exp in a.exps:
                for task in EXPS[exp][0]:
                    for fold in a.folds:
                        run_one(X, m, name, exp, task, seed, fold, a.epochs or locked[name], out, cfg["train"])


if __name__ == "__main__":
    main()
