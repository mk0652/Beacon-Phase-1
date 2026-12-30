"""Small simulated panel with known effects, for the engine tests."""
import numpy as np
import pandas as pd

from backend.engine import transforms as tf
from backend.engine.panel import Panel


def make(E=400, T=36, seed=1, rho=0.0, noise=1.0):
    r = np.random.default_rng(seed)
    base = r.gamma(4, 3, E)
    per = pd.date_range("2023-11-01", periods=T, freq="MS")
    x = {"calls": r.poisson(np.clip(base[:, None] / 6 * (1 + 0.5 * np.sin(np.arange(T) / 3 + r.uniform(0, 6, E)[:, None])), 0.1, None)).astype(float),
         "samples": r.poisson(1.5, (E, T)) * 5.0, "emails": r.poisson(0.8, (E, T)).astype(float)}
    tr = {"calls": dict(alpha=0.6, window=2, saturation="power", params={"p": 0.6}),
          "samples": dict(alpha=0.4, window=2, saturation="log", params={"k": 1.0}),
          "emails": dict(alpha=0.2, window=1, saturation="negex", params={"k": 1.0})}
    beta = {"calls": 3.0, "samples": 1.5, "emails": 1.0}
    y = base[:, None] + 1.0 * np.linspace(-1, 1, T) + noise * r.standard_normal((E, T))
    z = {}
    for k in x:
        z[k], _ = tf.apply(x[k], tf.clean_transform(tr[k]))
        y = y + beta[k] * z[k]
    if rho:
        for t in range(1, T):
            y[:, t] += rho * y[:, t - 1]
    attrs = pd.DataFrame({"segment": r.choice(["A", "B", "C"], E), "population": r.integers(100_000, 900_000, E)})
    p = Panel("hcp", np.array([f"H{i}" for i in range(E)]), per, {**x, "rx": y}, attrs, {"launch": (np.arange(T) > 20) * 1.0}, {k: v.sum(0) * 10 for k, v in x.items()})
    ch = [{"name": k, "transform": tr[k]} for k in x]
    return p, ch, beta, z
