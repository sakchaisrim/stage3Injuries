"""Phase 1: find duplicates and same-wound images. Originals are read only."""
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
TRANSFORMS = [(flip, rot) for flip in (0, 1) for rot in range(4)]


def load_config():
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


def list_images(cfg):
    rows = []
    for folder, stage in cfg["stage_folders"].items():
        for p in sorted((ROOT / cfg["paths"]["image_root"] / folder).glob("*.jpg")):
            rows.append({"path": p.relative_to(ROOT).as_posix(), "stage": stage,
                         "md5": hashlib.md5(p.read_bytes()).hexdigest()})
    return pd.DataFrame(rows)


def read_rgb(rel):
    """PIL handles Thai paths on Windows; cv2.imread does not."""
    with Image.open(ROOT / rel) as im:
        return np.asarray(im.convert("RGB")).copy()


def apply_tf(img, k):
    flip, rot = TRANSFORMS[k]
    return np.rot90(img[:, ::-1] if flip else img, rot).copy()


def extract_features(imgs, batch=64):
    """L2-normalised ResNet-18 features, shape (transform, image, 512)."""
    from torchvision.models import ResNet18_Weights, resnet18
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Identity()
    net.eval().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for k in range(len(TRANSFORMS)):
            fs = []
            for i in range(0, len(imgs), batch):
                x = np.stack([apply_tf(im, k) for im in imgs[i:i + batch]])
                x = torch.from_numpy(x).to(dev).permute(0, 3, 1, 2).float() / 255
                fs.append(torch.nn.functional.normalize(net((x - mean) / std), dim=1).cpu())
            out.append(torch.cat(fs).numpy())
    return np.stack(out)


def sift_features(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return cv2.SIFT_create(contrastThreshold=0.02).detectAndCompute(gray, None)


def sift_inliers(a, b):
    """Distinct RANSAC homography inliers after a 0.75 ratio test.
    Counting distinct keypoints rejects many-to-one matches that collapse onto a few points."""
    (ka, da), (kb, db) = sift_features(a), sift_features(b)
    if da is None or db is None or len(ka) < 4 or len(kb) < 4:
        return 0
    good = [m[0] for m in cv2.BFMatcher().knnMatch(da, db, k=2)
            if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
    if len(good) < 4:
        return 0
    cv2.setRNGSeed(0)
    _, mask = cv2.findHomography(np.float32([ka[m.queryIdx].pt for m in good]),
                                 np.float32([kb[m.trainIdx].pt for m in good]), cv2.RANSAC, 5.0)
    if mask is None:
        return 0
    ok = [m for m, z in zip(good, mask.ravel()) if z]
    return min(len({ka[m.queryIdx].pt for m in ok}), len({kb[m.trainIdx].pt for m in ok}))


def best_sift(a, b, cos_by_tf):
    """SIFT tolerates rotation but not mirroring, so test both mirror states.
    Returns (inliers, transform); the transform only orients b for display and alignment."""
    order = np.argsort(-cos_by_tf)
    ks = [next(k for k in order if TRANSFORMS[k][0] == f) for f in (0, 1)]
    ks.sort(key=lambda k: -cos_by_tf[k])
    n = [sift_inliers(a, apply_tf(b, k)) for k in ks]
    w = int(np.argmax(n))
    return (n[w], ks[w]) if n[w] >= 10 else (n[0], ks[0])


def find_pairs(df, imgs, cosine_min):
    F = extract_features(imgs)
    sim = np.stack([F[0] @ F[k].T for k in range(len(F))])
    # transform k of j against original i; symmetrise over both directions
    best = np.maximum(sim.max(0), sim.max(0).T)
    rows = []
    for i, j in zip(*np.where(np.triu(best, 1) > cosine_min)):
        fwd = sim[:, i, j].max() >= sim[:, j, i].max()
        a, b = (i, j) if fwd else (j, i)
        n, k = best_sift(imgs[a], imgs[b], sim[:, a, b])
        k = int(k)
        diff = np.abs(imgs[a].astype(int) - apply_tf(imgs[b], k)).mean()
        rows.append({"i": a, "j": b, "cosine": float(best[i, j]), "tf": k,
                     "inliers": n,
                     "mad": float(diff), "same_md5": df.md5[a] == df.md5[b]})
    return pd.DataFrame(rows)


def aligned_residual(a, b):
    """Median abs grey difference (blurred, gain-corrected) after homography alignment, and overlap."""
    (ka, da), (kb, db) = sift_features(a), sift_features(b)
    good = [m[0] for m in cv2.BFMatcher().knnMatch(da, db, k=2)
            if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
    cv2.setRNGSeed(0)
    H, _ = cv2.findHomography(np.float32([kb[m.trainIdx].pt for m in good]),
                              np.float32([ka[m.queryIdx].pt for m in good]), cv2.RANSAC, 5.0)
    if H is None:
        return np.nan, 0.0
    size = (a.shape[1], a.shape[0])
    ga, gb = (cv2.GaussianBlur(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), (5, 5), 0) for x in (a, b))
    wb = cv2.warpPerspective(gb, H, size).astype(float)
    valid = cv2.warpPerspective(np.ones_like(gb), H, size) > 0
    if valid.mean() < 0.05:
        return np.nan, float(valid.mean())
    d = ga.astype(float)[valid] - wb[valid]
    return float(np.median(np.abs(d - np.median(d)))), float(valid.mean())


def load_pairs():
    """Cosine candidates plus pairs found only by the all-pairs SIFT check (extra=True)."""
    p = pd.read_csv(ROOT / "data/candidate_pairs.csv", encoding="utf-8-sig").assign(extra=False)
    f = ROOT / "data/extra_pairs.csv"
    if f.exists():
        p = pd.concat([p, pd.read_csv(f, encoding="utf-8-sig").assign(extra=True)], ignore_index=True)
    return p


def classify_pairs(pairs, cfg):
    """Apply the locked rule, then any decision the user recorded in review_decisions.csv."""
    c = cfg["dedup"]
    p = pairs.copy()
    p["sift_ok"] = p.inliers >= c["sift_min_inliers"]
    p["decision"] = np.where((p.cosine > c["cosine_auto_group"]) | p.sift_ok, "same_wound", "different")
    p.loc[p.extra, "decision"] = "different"  # outside the locked rule until the user confirms
    p.loc[p.same_md5 | (p.sift_ok & (p.mad < 2)), "decision"] = "same_image"
    p["source"] = "rule"
    f = ROOT / "data/review_decisions.csv"
    if f.exists():
        for r in pd.read_csv(f, encoding="utf-8-sig").itertuples():
            hit = [{a, b} == {r.path_a, r.path_b} for a, b in zip(p.path_a, p.path_b)]
            assert sum(hit) == 1, f"unknown pair {r.path_a} {r.path_b}"
            assert r.decision in ("same_image", "same_wound", "different"), r.decision
            p.loc[hit, ["decision", "source"]] = [r.decision, "user"]
    return p


def _components(n, p):
    g = coo_matrix((np.ones(len(p)), (p.i, p.j)), shape=(n, n))
    return connected_components(g, directed=False)[1]


def build_manifest(df, p, cfg):
    m = df[["path", "stage"]].copy()
    m["group_id"] = _components(len(m), p[p.decision != "different"])
    m["exclude"], m["reason"] = False, ""
    same = _components(len(m), p[p.decision == "same_image"])
    for c in np.where(np.bincount(same) > 1)[0]:
        idx = np.where(same == c)[0]
        if m.stage.iloc[idx].nunique() > 1:
            m.loc[idx, ["exclude", "reason"]] = [True, "same image with conflicting stage labels"]
        else:
            m.loc[idx[1:], ["exclude", "reason"]] = [True, f"duplicate of {Path(m.path[idx[0]]).name}"]
    m["fold"] = -1
    keep = m.index[~m.exclude]
    f = cfg["folds"]
    cv = StratifiedGroupKFold(f["n_splits"], shuffle=f["shuffle"], random_state=f["random_state"])
    for k, (_, te) in enumerate(cv.split(keep, m.stage[keep], m.group_id[keep])):
        m.loc[keep[te], "fold"] = k
    return m[["path", "stage", "group_id", "fold", "exclude", "reason"]]


def make_pairs(cfg):
    df = list_images(cfg)
    imgs = [read_rgb(p) for p in df.path]
    p = find_pairs(df, imgs, cfg["dedup"]["cosine_candidate"])
    p["path_a"], p["path_b"] = df.path.values[p.i], df.path.values[p.j]
    p["stage_a"], p["stage_b"] = df.stage.values[p.i], df.stage.values[p.j]
    p["residual"], p["overlap"] = np.nan, np.nan
    for r in p[p.inliers >= cfg["dedup"]["sift_min_inliers"]].index:
        p.loc[r, ["residual", "overlap"]] = aligned_residual(imgs[p.i[r]], apply_tf(imgs[p.j[r]], p.tf[r]))
    p.sort_values("cosine", ascending=False).to_csv(
        ROOT / "data/candidate_pairs.csv", index=False, encoding="utf-8-sig")


def make_extra_pairs(cfg):
    """Pairs the all-pairs SIFT check supports but the cosine threshold missed."""
    df = list_images(cfg)
    h = pd.read_csv(ROOT / "data/sift_all_pairs.csv")
    h = h[h[["ua", "ub"]].min(axis=1) >= 10]
    c = pd.read_csv(ROOT / "data/candidate_pairs.csv", encoding="utf-8-sig")
    seen = {frozenset(t) for t in zip(c.i, c.j)}
    h = h[[frozenset(t) not in seen for t in zip(h.i, h.j)]]
    used = sorted({*h.i, *h.j})
    F = extract_features([read_rgb(df.path[i]) for i in used])
    rows = []
    for r in h.itertuples():
        a, b = read_rgb(df.path[r.i]), read_rgb(df.path[r.j])
        cos = F[0, used.index(r.i)] @ F[:, used.index(r.j)].T
        k = max((k for k in range(8) if TRANSFORMS[k][0] == r.flip), key=lambda k: cos[k])
        rows.append({"i": r.i, "j": r.j, "cosine": cos.max(), "tf": k, "inliers": min(r.ua, r.ub),
                     "mad": np.abs(a.astype(int) - apply_tf(b, k)).mean(), "same_md5": False,
                     "path_a": df.path[r.i], "path_b": df.path[r.j],
                     "stage_a": df.stage[r.i], "stage_b": df.stage[r.j]})
    pd.DataFrame(rows).to_csv(ROOT / "data/extra_pairs.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":  # python src/data.py [pairs] ; without "pairs" only the manifest is rebuilt
    cfg = load_config()
    if "pairs" in sys.argv:
        make_pairs(cfg)
        make_extra_pairs(cfg)
    p = classify_pairs(load_pairs(), cfg)
    m = build_manifest(list_images(cfg), p, cfg)
    m.to_csv(ROOT / cfg["paths"]["manifest"], index=False, encoding="utf-8-sig")
    print(p.decision.value_counts().to_dict(), "| excluded", int(m.exclude.sum()))
    print(pd.crosstab(m.fold, m.stage, margins=True))
