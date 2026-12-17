"""Fast unit tests for the MLP pipeline. Run with:  pytest -q"""
import numpy as np
import pandas as pd
import pytest
import torch

from creditseq.models import MLP
from creditseq.preprocessing import TabularPreprocessor
from creditseq.train import TrainConfig, make_loader, predict, set_seed, train_model


@pytest.fixture
def toy_features():
    rng = np.random.default_rng(0)
    n = 600
    y = (rng.random(n) < 0.3).astype(int)
    df = pd.DataFrame({
        "customer_ID": [f"c{i}" for i in range(n)],
        "P_2_last": np.where(rng.random(n) < 0.1, np.nan, rng.normal(0.7, 0.2, n) - 0.5 * y),
        "B_1_mean": rng.normal(0, 1, n) + y,
        "D_134_is_missing": (rng.random(n) < 0.9).astype("int8"),
        "const": 1.0,
        "D_63_last": rng.integers(-1, 4, n).astype("int8"),
        "target": y,
    })
    df["D_135_is_missing"] = df["D_134_is_missing"]          # exact duplicate
    return df


def test_preprocessor_drops_constant_and_duplicates(toy_features):
    pre = TabularPreprocessor().fit(toy_features)
    assert set(pre.dropped) == {"const", "D_135_is_missing"}


def test_preprocessor_output_is_clean_and_stable(toy_features, tmp_path):
    pre = TabularPreprocessor().fit(toy_features)
    X = pre.transform(toy_features)
    assert X.dtype == np.float32 and X.shape == (len(toy_features), pre.n_features)
    assert np.isfinite(X).all()

    pre.save(tmp_path / "pre.pkl")
    X2 = TabularPreprocessor.load(tmp_path / "pre.pkl").transform(toy_features)
    np.testing.assert_array_equal(X, X2)


def test_unseen_category_is_ignored(toy_features):
    pre = TabularPreprocessor().fit(toy_features)
    new = toy_features.head(3).copy()
    new["D_63_last"] = 99                                      # category never seen in training
    assert np.isfinite(pre.transform(new)).all()


def test_mlp_returns_one_logit_per_row():
    model = MLP(n_in=10, hidden=(8, 4))
    out = model(torch.randn(5, 10))
    assert out.shape == (5,)


def test_training_learns_signal(toy_features):
    pre = TabularPreprocessor().fit(toy_features)
    X, y = pre.transform(toy_features), toy_features["target"].to_numpy()
    cfg = TrainConfig(batch_size=128, max_epochs=10, patience=10)
    set_seed(cfg.seed)
    model, hist = train_model(MLP(pre.n_features, hidden=(16,)),
                              make_loader(X, y, 128, shuffle=True), make_loader(X, y, 256),
                              y, cfg)
    assert max(h["val_auc"] for h in hist) > 0.8
    assert predict(model, make_loader(X, batch_size=256), labeled=False).shape == (len(X),)


def test_bootstrap_paired_difference_of_identical_models_is_zero():
    from creditseq.evaluate import bootstrap_compare
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.3).astype(int)
    p = rng.random(2000) + y
    res = bootstrap_compare(y, {"a": p, "b": p.copy(), "noise": rng.random(2000)}, baseline="a", n_boot=50)
    assert res.loc["b", "amex_metric_diff_lo"] == res.loc["b", "amex_metric_diff_hi"] == 0
    assert res.loc["noise", "auc_diff_hi"] < 0          # a random model is clearly worse
    assert res.loc["a", "auc_lo"] <= res.loc["a", "auc"] <= res.loc["a", "auc_hi"]
