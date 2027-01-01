"""Choose epochs per model on an inner 80:20 grouped split of each outer training set (E1, seed 0).
Rule approved before running: best mean macro-F1; within 0.01 of the best, take the fewest epochs."""
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

import data
import train
from models import NAMES

GRID, TOL = (5, 10, 15, 20, 30), 0.01


def inner_split(m, y, fold):
    tr, _ = train.split(m, y, "E1", "cls", fold)
    a, b = next(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(tr, y[tr], m.group_id[tr]))
    return tr[a], tr[b]


def choose(d):
    s = d.groupby("epochs").macro_f1.mean()
    return int(s.index[s >= s.max() - TOL].min())


if __name__ == "__main__":
    cfg = data.load_config()
    m = train.load_manifest(cfg)
    y = train.make_labels(m, "E1", 0)
    X = torch.from_numpy(np.stack([data.read_rgb(p) for p in m.path])).permute(0, 3, 1, 2).contiguous().cuda()
    f = data.ROOT / cfg["paths"]["tables"] / "epoch_selection.csv"
    rows = pd.read_csv(f).to_dict("records") if f.exists() else []
    done = {(r["model"], r["epochs"], r["fold"]) for r in rows}
    for name in NAMES:
        for ep in GRID:
            for fold in range(5):
                if (name, ep, fold) in done:
                    continue
                t0 = time.time()
                fit_idx, val_idx = inner_split(m, y, fold)
                assert not (m.fold[np.r_[fit_idx, val_idx]] == fold).any()
                assert not set(m.group_id[fit_idx]) & set(m.group_id[val_idx])
                net, loss = train.fit(name, "cls", X, y, fit_idx, 0, ep, cfg["train"])
                h = train.predict(net, X, val_idx, "cls").argmax(1) + 1
                rows.append({"model": name, "epochs": ep, "fold": fold, "n_fit": len(fit_idx), "n_val": len(val_idx),
                             "macro_f1": f1_score(y[val_idx], h, average="macro"), "accuracy": (h == y[val_idx]).mean(),
                             "train_loss": loss[-1], "seconds": round(time.time() - t0, 1)})
                pd.DataFrame(rows).to_csv(f, index=False)
            d = pd.DataFrame(rows).query("model == @name and epochs == @ep")
            print(name, ep, f"macro-F1 {d.macro_f1.mean():.4f} (sd {d.macro_f1.std():.3f}), {d.seconds.mean():.0f}s/run", flush=True)
        print("CHOSEN", name, choose(pd.DataFrame(rows).query("model == @name")), flush=True)
