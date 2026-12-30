"""Adstock and saturation. All functions work on arrays shaped (entities, periods),
so one market's or prescriber's history can never leak into the next one."""
from __future__ import annotations

import numpy as np

SATURATIONS = {
    "none": {"label": "None (linear)", "params": []},
    "power": {"label": "Power  x^p", "params": [["p", 0.5, 0.05, 1.0]]},
    "log": {"label": "Log  ln(1 + k*x)", "params": [["k", 1.0, 0.01, 20.0]]},
    "negex": {"label": "Neg. exponential  1 - exp(-k*x)", "params": [["k", 1.0, 0.01, 20.0]]},
    "hill": {"label": "Hill S-curve  x^s / (c^s + x^s)", "params": [["c", 1.0, 0.05, 20.0], ["s", 1.5, 0.5, 5.0]]},
}

DEFAULT_TRANSFORM = {"alpha": 0.4, "window": 2, "delay": 0, "saturation": "power", "params": {"p": 0.6}, "scale": "typical"}


def clean_transform(t: dict | None) -> dict:
    """Validate a transform and fill gaps. Raises ValueError with a readable message."""
    extra = set(t or {}) - set(DEFAULT_TRANSFORM)
    if extra:
        raise ValueError(f"Unknown transform setting: {', '.join(sorted(extra))}.")
    out = {**DEFAULT_TRANSFORM, **(t or {})}
    out["alpha"] = float(out["alpha"])
    out["window"] = int(out["window"])
    out["delay"] = int(out["delay"])
    if not 0 <= out["alpha"] < 1:
        raise ValueError(f"Adstock decay must be at least 0 and below 1 (got {out['alpha']}).")
    if not 0 <= out["window"] <= 26:
        raise ValueError(f"Carry-over window must be 0 to 26 periods (got {out['window']}).")
    if not 0 <= out["delay"] <= 12:
        raise ValueError(f"Delay must be 0 to 12 periods (got {out['delay']}).")
    sat = out["saturation"]
    if sat not in SATURATIONS:
        raise ValueError(f"Unknown saturation '{sat}'. Use one of: {', '.join(SATURATIONS)}.")
    params = {}
    for name, default, lo, hi in SATURATIONS[sat]["params"]:
        v = float((out.get("params") or {}).get(name, default))
        if not (np.isfinite(v) and v > 0):
            raise ValueError(f"Saturation parameter {name} must be above 0 (got {v}).")
        params[name] = v
    out["params"] = params
    if out["scale"] not in ("typical", "raw"):
        raise ValueError("Saturation scale must be 'typical' or 'raw'.")
    return {k: out[k] for k in ("alpha", "window", "delay", "saturation", "params", "scale")}


def adstock(x: np.ndarray, alpha: float, window: int, delay: int = 0) -> np.ndarray:
    """x_t + a*x_(t-1) + ... + a^window * x_(t-window), optionally shifted by `delay`."""
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    T = x.shape[1]
    for k in range(window + 1):
        w = alpha ** k if k else 1.0
        lag = k + delay
        if lag >= T or w == 0:
            continue
        out[:, lag:] += w * x[:, : T - lag]
    return out


def typical_level(a: np.ndarray) -> float:
    """Mean of the non-zero adstocked activity: the reference point for saturation parameters."""
    nz = a[a > 0]
    return float(nz.mean()) if nz.size else 1.0


def saturate(x: np.ndarray, kind: str, params: dict) -> np.ndarray:
    x = np.maximum(x, 0.0)
    if kind == "none":
        return x
    if kind == "power":
        return np.power(x, params["p"])
    if kind == "log":
        return np.log1p(params["k"] * x)
    if kind == "negex":
        return -np.expm1(-params["k"] * x)
    if kind == "hill":
        xs = np.power(x, params["s"])
        return xs / (params["c"] ** params["s"] + xs)
    raise ValueError(f"Unknown saturation '{kind}'.")


def apply(x: np.ndarray, t: dict, reference: float | None = None) -> tuple[np.ndarray, float]:
    """Adstock then saturate. Returns (values, reference level used).

    Pass the stored `reference` when re-scoring a fitted model (response curves,
    other windows), so the curve does not move with the data it is applied to."""
    a = adstock(x, t["alpha"], t["window"], t["delay"])
    if reference is None:
        reference = typical_level(a) if t["scale"] == "typical" else 1.0
    return saturate(a / reference, t["saturation"], t["params"]), reference


def describe(t: dict) -> str:
    p = ", ".join(f"{k}={v:g}" for k, v in t["params"].items())
    return f"decay {t['alpha']:g} over {t['window']} periods" + (f", delay {t['delay']}" if t["delay"] else "") + \
        f", {t['saturation']}" + (f" ({p})" if p else "")
