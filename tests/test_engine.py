import numpy as np
import pytest

from backend.engine import model, transforms as tf
from tests.sim import make


def est(res, n):
    return next(c for c in res["coefs"] if c["name"] == n)


def test_adstock_matches_hand_calculation():
    x = np.array([[1.0, 0, 0, 2], [0, 5, 0, 0]])
    a = tf.adstock(x, 0.5, 2)
    assert np.allclose(a, [[1, .5, .25, 2], [0, 5, 2.5, 1.25]])
    assert np.allclose(tf.adstock(x, 0.5, 1, delay=1), [[0, 1, .5, 0], [0, 0, 5, 2.5]])


def test_bad_transform_is_rejected():
    for bad in ({"alpha": 1.0}, {"window": -1}, {"saturation": "x"}, {"saturation": "power", "params": {"p": 0}}):
        with pytest.raises(ValueError):
            tf.clean_transform(bad)


@pytest.mark.parametrize("family", ["ols", "nnls", "ridge", "enet", "bayes"])
@pytest.mark.parametrize("effect", ["fixed", "random"])
def test_recovers_known_effects(family, effect):
    p, ch, beta, _ = make()
    r = model.fit(p, model.default_spec("hcp", "rx", ch, family=family, entity_effect=effect))
    for k, b in beta.items():
        assert abs(est(r, k)["estimate"] - b) / b < 0.12, (family, effect, k, est(r, k))
        assert est(r, k)["low"] < est(r, k)["high"]
    s = r["series"]
    parts = np.array(s["base"]) + sum(np.array(v) for v in s["components"].values())
    assert np.allclose(parts, s["fitted"])


def test_carryover_recovered_with_fixed_effects():
    p, ch, beta, _ = make(E=1500, rho=0.4)
    r = model.fit(p, model.default_spec("hcp", "rx", ch, controls={"carryover": True, "trend": "linear", "seasonality": "none"}))
    assert abs(r["carryover"] - 0.4) < 0.05
    assert abs(est(r, "calls")["estimate"] - 3) < 0.35


def test_period_effects_equal_dummies():
    p, ch, _, _ = make(E=60, T=24)
    r = model.fit(p, model.default_spec("hcp", "rx", ch, holdout=0, controls={"seasonality": "period"}))
    import statsmodels.api as sm
    Z = [tf.apply(p.values[c["name"]], tf.clean_transform(c["transform"]))[0].ravel() for c in ch]
    D = np.column_stack(Z + [np.kron(np.eye(60), np.ones((24, 1))), np.kron(np.ones((60, 1)), np.eye(24))[:, 1:]])
    o = sm.OLS(p.values["rx"].ravel(), D).fit()
    assert np.allclose([est(r, c["name"])["estimate"] for c in ch], o.params[:3], rtol=1e-6)


def test_ols_intervals_match_statsmodels_cluster():
    p, ch, _, _ = make(E=80, T=24)
    r = model.fit(p, model.default_spec("hcp", "rx", ch, holdout=0, entity_effect="none", controls={"trend": "linear", "seasonality": "none"}))
    import statsmodels.api as sm
    Z = [tf.apply(p.values[c["name"]], tf.clean_transform(c["transform"]))[0].ravel() for c in ch]
    D = np.column_stack(Z + [np.tile(np.linspace(-1, 1, 24), 80), np.ones(80 * 24)])
    o = sm.OLS(p.values["rx"].ravel(), D).fit(cov_type="cluster", cov_kwds={"groups": np.repeat(np.arange(80), 24)})
    assert np.allclose([est(r, c["name"])["estimate"] for c in ch], o.params[:3], rtol=1e-6)
    assert np.allclose([est(r, c["name"])["sd"] for c in ch], o.bse[:3], rtol=0.08)


def test_hierarchical_finds_segment_differences():
    p, ch, beta, z = make(E=600)
    seg = p.attrs["segment"].to_numpy()
    p.values["rx"] = p.values["rx"] + (seg == "A")[:, None] * 2.0 * z["calls"]
    r = model.fit(p, model.default_spec("hcp", "rx", ch, family="bayes_hier", group_by="segment"))
    c = {x["group"]: x["estimate"] for x in r["coefs"] if x["name"] == "calls"}
    assert abs(c["A"] - 5) < 0.4 and abs(c["B"] - 3) < 0.4
    assert r["metrics"]["max_rhat"] < 1.05, r["metrics"]


def test_informative_prior_moves_a_weakly_identified_channel():
    p, ch, _, _ = make(E=30, T=24, noise=8)
    weak = model.fit(p, model.default_spec("hcp", "rx", ch, family="bayes"))
    strong = model.fit(p, model.default_spec("hcp", "rx", ch, family="bayes", priors={"emails": {"impact_pct": 1, "rel_sd": 0.1}}))
    assert est(strong, "emails")["sd"] < est(weak, "emails")["sd"] / 3
