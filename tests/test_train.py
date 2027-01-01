import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import data
import train
from models import NAMES, Net

CFG = data.load_config()
M = train.load_manifest(CFG)


@pytest.mark.parametrize("exp", list(train.EXPS))
def test_split_has_no_leak_and_scores_each_image_once(exp):
    y = train.make_labels(M, exp, 0)
    for task in train.EXPS[exp][0]:
        seen = []
        for fold in range(5):
            tr, te = train.split(M, y, exp, task, fold)
            assert not set(M.group_id[tr]) & set(M.group_id[te])
            assert (y[tr] > 0).all()
            if task == "reg":
                assert train.EXPS[exp][1] not in y[tr]
            seen += list(te)
        assert sorted(seen) == list(range(len(M)))


def test_hidden_stages():
    for exp, hidden in (("E2", 3), ("E3", 2)):
        for fold in range(5):
            tr, _ = train.split(M, train.make_labels(M, exp, 0), exp, "reg", fold)
            assert set(M.stage[tr]) == {1, 2, 3, 4} - {hidden}


def test_e4_arms_are_matched_in_size():
    a, b = (train.make_labels(M, e, 3) for e in ("E4a", "E4b"))
    assert [(a == s).sum() for s in (1, 2, 3, 4)] == [(b == s).sum() for s in (1, 2, 3, 4)]
    assert M.stage[a == 3].value_counts().to_dict() == {4: 144, 2: 56}
    assert set(M.stage[b == 3]) == {3} and (a[M.stage == 3] == 0).all()
    assert (a != train.make_labels(M, "E4a", 4)).any()


@pytest.mark.parametrize("rate", train.E5_RATES)
def test_e5_swaps_the_stated_share(rate):
    y, s = train.make_labels(M, f"E5_{rate}", 0), M.stage.to_numpy()
    for a, b in ((3, 4), (4, 3)):
        assert (y[s == a] == b).sum() == round(rate / 100 * (s == a).sum())
    assert (y[s < 3] == s[s < 3]).all()


def test_augment_only_moves_pixels():
    x = torch.randint(0, 256, (16, 3, 8, 8), dtype=torch.uint8)
    out = train.augment(x, torch.Generator().manual_seed(0))
    assert torch.equal(x.flatten(2).sort(2).values, out.flatten(2).sort(2).values)
    assert not torch.equal(x, out)


@pytest.mark.parametrize("name", NAMES)
def test_regression_output_is_raw_in_eval(name):
    torch.manual_seed(0)
    net = Net(name, 1, 0.3).eval()
    assert all(p.requires_grad for p in net.parameters())
    with torch.no_grad():
        out = net(torch.rand(6, 3, 224, 224) * torch.linspace(0.1, 1, 6).view(-1, 1, 1, 1))
    assert out.shape == (6, 1) and out.std() > 1e-3


@pytest.mark.parametrize("name", NAMES)
def test_param_groups_cover_everything_once(name):
    net = Net(name, 4, 0.3)
    ids = [id(p) for g in net.param_groups(1e-4, 1e-3) for p in g["params"]]
    assert len(ids) == len(set(ids)) == len(list(net.parameters()))
