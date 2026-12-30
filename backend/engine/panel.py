"""Balanced entity x period panel and design-matrix construction."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import transforms as tf


@dataclass
class Panel:
    level: str                       # 'hcp' or 'dma'
    entities: np.ndarray             # (E,) ids as text
    periods: pd.DatetimeIndex        # (T,)
    values: dict[str, np.ndarray]    # name -> (E, T)
    attrs: pd.DataFrame              # indexed like entities
    events: dict[str, np.ndarray] = field(default_factory=dict)   # name -> (T,)
    spend: dict[str, np.ndarray] = field(default_factory=dict)    # channel -> (T,) total spend
    freq: str = "month"

    @property
    def shape(self):
        return len(self.entities), len(self.periods)

    def window(self, start=None, end=None) -> slice:
        p = self.periods
        i = int(p.searchsorted(pd.Timestamp(start))) if start else 0
        j = int(p.searchsorted(pd.Timestamp(end), side="right")) if end else len(p)
        return slice(i, j)

    def size(self, col: str | None) -> np.ndarray:
        """Per-entity size used to normalise (population in thousands, or HCP count)."""
        if not col:
            return np.ones(len(self.entities))
        if col not in self.attrs:
            raise ValueError(f"'{col}' is not available as a size variable at this level.")
        s = pd.to_numeric(self.attrs[col], errors="coerce").to_numpy(float).copy()
        if not np.isfinite(s).all() or (s <= 0).any():
            raise ValueError(f"'{col}' has missing or zero values for {int((~(s > 0)).sum())} entities, so it cannot be used to normalise.")
        return s / 1000.0 if "pop" in col.lower() else s


def from_frame(df: pd.DataFrame, meta: dict) -> Panel:
    """Build a Panel from a balanced ARD frame (see data.ard.build)."""
    ent, per = meta["entity"], meta["period"]
    df = df.sort_values([ent, per])
    entities = df[ent].unique()
    periods = pd.DatetimeIndex(np.sort(df[per].unique()))
    E, T = len(entities), len(periods)
    if len(df) != E * T:
        raise ValueError("The analytical dataset is not balanced (one row per entity and period).")
    vals = {c: df[c].to_numpy(float).reshape(E, T) for c in meta["measures"]}
    first = df.drop_duplicates(ent).set_index(ent)
    attrs = first[[c for c in meta["attributes"] if c in first]].copy()
    by_t = df.drop_duplicates(per).sort_values(per)
    events = {c: by_t[c].to_numpy(float) for c in meta["events"] if c in by_t}
    spend = {k: np.asarray(v, float) for k, v in meta.get("spend", {}).items()}
    return Panel(meta["level"], np.asarray(entities), periods, vals, attrs, events, spend, meta.get("freq", "month"))


TREND_CHOICES = ["none", "linear", "quadratic"]
SEASON_CHOICES = ["none", "annual", "annual2", "quarter_end", "month", "period"]


def time_controls(panel: Panel, sl: slice, controls: dict) -> dict[str, np.ndarray]:
    """Columns that vary over time only, each (T,) within the window."""
    idx = panel.periods[sl]
    T = len(idx)
    out: dict[str, np.ndarray] = {}
    season = controls.get("seasonality", "none")
    if season == "period":
        for i in range(1, T):
            v = np.zeros(T)
            v[i] = 1
            out[f"period_{idx[i].strftime('%Y-%m-%d')}"] = v
        return out  # period effects absorb trend, season and events
    t = np.linspace(-1, 1, T)
    if controls.get("trend") in ("linear", "quadratic"):
        out["trend"] = t
    if controls.get("trend") == "quadratic":
        out["trend_sq"] = t ** 2
    doy = 2 * np.pi * (idx.day_of_year.to_numpy(dtype=float) - 1) / 365.25
    if season in ("annual", "annual2"):
        out["season_sin1"], out["season_cos1"] = np.sin(doy), np.cos(doy)
    if season == "annual2":
        out["season_sin2"], out["season_cos2"] = np.sin(2 * doy), np.cos(2 * doy)
    if season == "month":                   # one level per calendar month: covers quarter-ends and January resets
        for m in sorted(set(idx.month))[1:]:
            out[f"month_{m:02d}"] = (idx.month == m).astype(float)
    if season == "quarter_end":
        out["quarter_end"] = np.isin(idx.month, [3, 6, 9, 12]).astype(float)
    for e in controls.get("events") or []:
        if e not in panel.events:
            raise ValueError(f"Event '{e}' is not in the dataset.")
        v = panel.events[e][sl]
        if np.ptp(v) > 0:
            out[f"event_{e}"] = v
    return out


@dataclass
class Design:
    names: list[str]
    kinds: list[str]         # channel | interaction | carryover | control
    X: np.ndarray            # (E, T, p) on the per-size scale
    y: np.ndarray            # (E, T) on the per-size scale
    size: np.ndarray         # (E,)
    sl: slice                # rows of the panel used
    refs: dict[str, float]   # saturation reference per channel
    total: np.ndarray        # (E, T) original outcome (total, before any residual step)

    @property
    def channel_idx(self):
        return [i for i, k in enumerate(self.kinds) if k in ("channel", "interaction")]


def channel_values(panel: Panel, ch: dict, factor: float = 1.0) -> np.ndarray:
    """Raw activity, divided by the channel's own basis (e.g. population in thousands) if it has one."""
    name = ch["name"]
    if name not in panel.values:
        raise ValueError(f"Channel '{name}' is not in the {panel.level.upper()} dataset.")
    x = panel.values[name] * factor
    return x / panel.size(ch["per"])[:, None] if ch.get("per") else x


def build_design(panel: Panel, spec: dict, outcome: np.ndarray | None = None, refs: dict | None = None) -> Design:
    """`outcome` replaces the target (used for the DMA-on-residual stage)."""
    target = spec["target"]
    if target not in panel.values:
        raise ValueError(f"Outcome '{target}' is not in the {panel.level.upper()} dataset.")
    total = panel.values[target]
    y_full = total if outcome is None else outcome
    size = panel.size(spec.get("size"))
    y_full = y_full / size[:, None]
    controls = spec.get("controls", {})
    sl = panel.window((spec.get("window") or {}).get("start"), (spec.get("window") or {}).get("end"))
    if controls.get("carryover") and sl.start == 0:
        sl = slice(1, sl.stop)       # the first period has no previous outcome
    T = sl.stop - sl.start
    if T < 12:
        raise ValueError(f"The modelling window has {T} periods. At least 12 are needed.")
    E = len(panel.entities)
    names, kinds, cols, new_refs, z = [], [], [], {}, {}
    if not spec.get("channels"):
        raise ValueError("Pick at least one channel.")
    for ch in spec["channels"]:
        t = tf.clean_transform(ch.get("transform"))
        v, r = tf.apply(channel_values(panel, ch), t, (refs or {}).get(ch["name"]))
        z[ch["name"]] = v
        new_refs[ch["name"]] = r
        names.append(ch["name"]); kinds.append("channel"); cols.append(v[:, sl])
    for a, b in spec.get("interactions") or []:
        if a not in z or b not in z:
            raise ValueError(f"The combined effect of {a} and {b} needs both channels in the model.")
        names.append(f"{a} x {b}"); kinds.append("interaction"); cols.append((z[a] * z[b])[:, sl])
    if controls.get("carryover"):
        lag = np.full_like(y_full, np.nan)
        lag[:, 1:] = y_full[:, :-1]
        names.append("carryover"); kinds.append("carryover"); cols.append(lag[:, sl])
    for k, v in time_controls(panel, sl, controls).items():
        names.append(k); kinds.append("control"); cols.append(np.broadcast_to(v, (E, T)))
    return Design(names, kinds, np.stack(cols, axis=2).astype(float), y_full[:, sl], size, sl, new_refs, total[:, sl])
