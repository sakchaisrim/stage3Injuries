import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import data

CFG = data.load_config()
M = pd.read_csv(data.ROOT / CFG["paths"]["manifest"], encoding="utf-8-sig", keep_default_na=False)
K = M[~M.exclude]


def test_every_original_listed_once():
    assert M.path.is_unique and set(M.path) == set(data.list_images(CFG).path)


def test_no_group_spans_folds():
    assert (K.groupby("group_id").fold.nunique() == 1).all()


def test_each_kept_image_in_exactly_one_fold():
    assert set(K.fold) == set(range(5)) and (M[M.exclude].fold == -1).all()


def test_no_identical_bytes_left():
    d = data.list_images(CFG).set_index("path").md5
    assert d[K.path].is_unique


def test_folds_are_stratified():
    share = pd.crosstab(K.fold, K.stage, normalize="index")
    assert (share - K.stage.value_counts(normalize=True)).abs().max().max() < 0.03


def test_split_is_reproducible():
    p = data.classify_pairs(data.load_pairs(), CFG)
    assert (data.build_manifest(data.list_images(CFG), p, CFG).fold.values == M.fold.values).all()
