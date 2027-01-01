"""Statistics. position, matched_auc and mixture_test are copied verbatim from EXPERIMENT_PLAN.md."""
import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, roc_auc_score

def position(q, stage, s, lo, hi):
    """Where stage s sits between its neighbours: 0 = lo, 1 = hi."""
    m = lambda k: np.median(q[stage == k])
    return (m(s) - m(lo)) / (m(hi) - m(lo))

def matched_auc(q, p_s, stage, s, lo, hi, caliper=0.1, repeats=100, seed=0):
    """q: severity from the model that never saw stage s.
    p_s: out-of-fold P(stage s) from the model trained on all stages."""
    rng = np.random.default_rng(seed)
    S = np.where(stage == s)[0]
    O = np.where((stage == lo) | (stage == hi))[0]
    aucs, n_pairs = [], []
    for _ in range(repeats):
        free = np.ones(len(O), bool)
        a, b = [], []
        for i in rng.permutation(S):
            c = np.where(free & (np.abs(q[O] - q[i]) < caliper))[0]
            if len(c):
                j = rng.choice(c)
                free[j] = False
                a.append(i)
                b.append(O[j])
        y = np.r_[np.ones(len(a)), np.zeros(len(b))]
        aucs.append(roc_auc_score(y, p_s[np.r_[a, b]]))
        n_pairs.append(len(a))
    return float(np.mean(aucs)), float(np.mean(n_pairs))

def mixture_test(q, stage, s, lo, hi, n_sim=1000, seed=0):
    """Best lo/hi mixture for stage s by KS distance, with a simulated p-value."""
    rng = np.random.default_rng(seed)
    L, H, T = (np.sort(q[stage == k]) for k in (lo, hi, s))
    W = np.linspace(0, 1, 41)
    def best(t):
        g = np.sort(np.r_[L, H, t])
        F = lambda v: np.searchsorted(np.sort(v), g, side="right") / len(v)
        fl, fh, ft = F(L), F(H), F(t)
        d = [np.abs(w * fl + (1 - w) * fh - ft).max() for w in W]
        k = int(np.argmin(d))
        return W[k], d[k]
    w, ks = best(T)
    null = []
    for _ in range(n_sim):
        z = np.where(rng.random(len(T)) < w, rng.choice(L, len(T)), rng.choice(H, len(T)))
        null.append(best(z)[1])
    p = (1 + np.sum(np.array(null) >= ks)) / (n_sim + 1)
    return {"weight_lo": float(w), "ks": float(ks), "p": float(p)}


def performance(y, p):
    """y: labels 1-4; p: (n, 4) out-of-fold probabilities."""
    h = p.argmax(1) + 1
    f = f1_score(y, h, labels=[1, 2, 3, 4], average=None)
    return {"accuracy": accuracy_score(y, h), "macro_f1": f.mean(),
            **{f"f1_{k + 1}": v for k, v in enumerate(f)},
            "qwk": cohen_kappa_score(y, h, weights="quadratic"),
            "confusion": confusion_matrix(y, h, labels=[1, 2, 3, 4])}


def matched_auc_seeds(runs, s, lo, hi, caliper=0.1, repeats=100):
    """Mean over seeds. runs: one dict per seed with arrays q, p, label, group."""
    r = [matched_auc(d["q"], d["p"], d["label"], s, lo, hi, caliper, repeats, seed=k) for k, d in enumerate(runs)]
    return float(np.mean([x[0] for x in r])), float(np.mean([x[1] for x in r]))


def bootstrap_draws(arms, s, lo, hi, caliper=0.1, n_boot=2000, repeats=10, seed=0):
    """Bootstrap draws of matched AUC, or of arms[0] - arms[1] when two arms are given.
    Each draw takes one seed, then resamples group_id with replacement. Both arms
    share the seed and the resampled groups, so the difference is paired."""
    rng = np.random.default_rng(seed)
    groups = np.unique(np.concatenate([d["group"] for runs in arms for d in runs]))
    rows = [[{g: np.where(d["group"] == g)[0] for g in np.unique(d["group"])} for d in runs] for runs in arms]
    draws = []
    for b in range(n_boot):
        k = rng.integers(len(arms[0]))
        pick = rng.choice(groups, len(groups))
        v = []
        for runs, ix in zip(arms, rows):
            i = np.concatenate([ix[k][g] for g in pick if g in ix[k]])
            d = runs[k]
            v.append(matched_auc(d["q"][i], d["p"][i], d["label"][i], s, lo, hi, caliper, repeats, seed=b)[0])
        draws.append(v[0] - v[1] if len(v) == 2 else v[0])
    return np.array(draws)


def bootstrap_ci(*args, **kw):
    """95% percentile interval of bootstrap_draws."""
    return tuple(float(x) for x in np.percentile(bootstrap_draws(*args, **kw), [2.5, 97.5]))
