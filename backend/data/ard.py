"""Join tagged files into balanced analytical datasets (ARDs) and prove nothing went missing."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .ingest import sales_parts, slug, words

METRIC_PREFERENCE = [
    ({"search", "sem"}, ["clicks", "click"]), ({"tv", "television", "radio", "audio"}, ["grps", "grp", "trps", "impressions"]),
    ({"email", "emails", "rte", "crm", "dnr"}, ["opens", "opened", "open", "clicks"]), ({"website", "web"}, ["sessions", "visits"]),
    ({"sample", "samples"}, ["quantity", "samples", "qty"]),
    ({"display", "social", "olv", "video", "programmatic", "endemic", "ehr"}, ["impressions", "views", "impression"]),
]
RATE_WORDS = {"grps", "grp", "trps", "reach", "rate", "share"}


def _by_role(cfg, role):
    return [c for c, v in cfg["columns"].items() if v["role"] == role]


def _one(cfg, role):
    x = _by_role(cfg, role)
    return x[0] if x else None


def key(s: pd.Series) -> pd.Series:
    """Canonical join key: text, trimmed, upper case, no '.0' left by spreadsheets."""
    return s.astype("string").str.strip().str.upper().str.replace(r"\.0$", "", regex=True)


def name_key(s: pd.Series) -> pd.Series:
    """Market names are written differently by each source ("New York, NY" and "New York NY")."""
    return key(s).str.replace(r"[^A-Z0-9]+", " ", regex=True).str.strip()


def clean(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, list[dict]]:
    log = []
    n = len(df)
    if cfg.get("dedupe"):
        df = df.drop_duplicates() if cfg["dedupe"] == "__row__" else df.drop_duplicates(cfg["dedupe"])
        if len(df) < n:
            log.append({"step": "Duplicates dropped", "rows": n - len(df)})
    for f in cfg.get("filters", []):
        m = len(df)
        df = df[df[f["column"]].isin(f["keep"])]
        if len(df) < m:
            log.append({"step": f"{f['column']} not in {', '.join(map(str, f['keep']))}", "rows": m - len(df)})
    for f in cfg.get("fixes", []):
        if f["type"] == "sum":
            miss = df[f["column"]].isna()
            if miss.any():
                df = df.copy()
                df.loc[miss, f["column"]] = df.loc[miss, f["parts"]].sum(axis=1, min_count=len(f["parts"]))
                log.append({"step": f"{f['column']} rebuilt as {' + '.join(f['parts'])}", "rows": int(miss.sum()), "kept": True})
    return df, log


def link_details(files: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """Join each event table to its attendee list on the event ID, one event to many attendees.
    Attendees of events that were filtered out go too. Returns (files, steps, notes)."""
    det = [f for f in files if f["config"]["kind"] == "event_details" and "df" in f]
    out, steps, notes, used = [f for f in files], [], [], set()
    for i, f in enumerate(out):
        if f["config"]["kind"] != "hcp_activity" or "df" not in f:
            continue
        for d in det:
            best = None
            for a in _by_role(f["config"], "row_id"):
                for b in _by_role(d["config"], "row_id"):
                    kb = key(d["df"][b])
                    if kb.is_unique:
                        m = float(key(f["df"][a]).isin(set(kb.dropna())).mean())
                        if m > 0.5 and (best is None or (m, a == b) > best[0]):
                            best = ((m, a == b), a, b)
            if not best:
                continue
            _, a, b = best
            used.add(d["id"])
            raw, dc, fc = d["df"], d["config"], f["config"]
            kept, _ = clean(raw, dc)
            left = f["df"].assign(_k=key(f["df"][a]))
            known, ok = left["_k"].isin(set(key(raw[b]))), left["_k"].isin(set(key(kept[b])))
            if (known & ~ok).any():
                steps.append({"file": f["name"], "step": f"Attendees of events left out in {d['name']}", "rows": int((known & ~ok).sum())})
            left = left[~(known & ~ok)]
            if (~known).any():
                notes.append({"level": "warn", "text": f"{int((~known).sum()):,} rows of {f['name']} have no event in {d['name']}, so they carry no event cost."})
            cols, take = dict(fc["columns"]), []
            for c, v in dc["columns"].items():
                if c == b or c in left or v["role"] not in ("category", "spend", "date") or v["role"] in ("spend", "date") and _by_role(fc, v["role"]):
                    continue
                take.append(c); cols[c] = {**v, "why": f"from {d['name']}"}
            cfg = {**fc, "columns": cols}
            sp = next((c for c in take if cols[c]["role"] == "spend"), None)
            if sp:
                cfg["share_spend"] = a
                empty = ~key(kept[b]).isin(set(left["_k"]))
                cost = float(pd.to_numeric(kept.loc[empty.to_numpy(), sp], errors="coerce").sum())
                if cost:
                    notes.append({"level": "warn", "text": f"{int(empty.sum()):,} events in {d['name']} have no attendees in {f['name']}. Their cost of {cost:,.0f} is not in the channel's spend."})
            left = left.merge(kept.assign(_k=key(kept[b]))[["_k", *take]], on="_k", how="left", validate="many_to_one").drop(columns="_k")
            out[i] = f = {**f, "df": left, "config": cfg}
            steps.append({"file": f["name"], "step": f"Joined to {d['name']} on {a}", "rows": len(left), "kept": True})
    for d in det:
        if d["id"] not in used:
            notes.append({"level": "warn", "text": f"{d['name']} looks like an event table, but no attendee file shares its event IDs, so it is not used."})
    return out, steps, notes


def sales_name(col: str) -> str:
    """dma_trx in a market file is trx at market level, not a second measure."""
    return re.sub(r"^(dma|npi|hcp)_(?=.)", "", slug(col))


def variable_catalogue(files: list[dict]) -> list[dict]:
    """Every sales and activity variable the tagged files offer, with one recommended metric per channel.
    files: [{id, name, config, columns}]"""
    out = []
    files, _, _ = link_details(files)
    for f in files:
        cfg = f["config"]
        if cfg["kind"] not in ("sales", "hcp_activity", "dma_activity", "combined"):
            continue
        level = "hcp" if _by_role(cfg, "hcp_id") else "dma"
        sales = _by_role(cfg, "sales")
        fam = sales_parts(f["df"], sales) if "df" in f else []
        part_of = {c: x for x in fam for c in x["parts"]}
        base = {"file_id": f["id"], "file": f["name"], "role": "sales", "level": level, "channel": None, "agg": "sum"}
        for x in fam:
            if not x["total"]:
                out.append({**base, "name": x["metric"], "column": "+".join(x["parts"]), "columns": x["parts"], "use": True, "why": f"Total of {len(x['parts'])} product columns"})
        for c in sales:
            x = part_of.get(c)
            out.append({**base, "name": sales_name(c), "column": c, "use": not x and bool(pd.to_numeric(f["df"][c], errors="coerce").abs().sum() > 0 if "df" in f else True), "why": f"One product. Already inside {sales_name(x['total']) if x['total'] else x['metric']}, so using both would count it twice" if x else "Sales metric"})
        if cfg["kind"] == "combined":
            spend = {tuple(w for w in words(c) if w not in ("spend", "cost", "usd")): c for c in _by_role(cfg, "spend")}
            lone = _by_role(cfg, "activity")
            lone_spend = _by_role(cfg, "spend")
            for c in lone:
                w = words(c)
                sp = next((s for k, s in spend.items() if k and tuple(w[:len(k)]) == k), None)
                ch = "_".join(next((k for k in spend if k and tuple(w[:len(k)]) == k), w))
                if len(lone) == 1:
                    ch = cfg.get("channel") or ch
                    sp = lone_spend[0] if len(lone_spend) == 1 else sp
                out.append({"name": slug(c), "file_id": f["id"], "file": f["name"], "column": c, "role": "activity", "level": level, "channel": ch,
                            "agg": "mean" if set(w) & RATE_WORDS else "sum", "use": True, "spend_column": sp, "why": "Activity column"})
        elif cfg["kind"] in ("hcp_activity", "dma_activity"):
            ch = cfg["channel"]
            acts = _by_role(cfg, "activity")
            spend = _one(cfg, "spend")
            mets = [(c, ch if slug(c) in ("quantity", "qty", "count") else slug(c) if ch in slug(c) or slug(c) in (ch, ch.rstrip("s")) or set(words(ch)) <= set(words(c)) else f"{ch}_{slug(c)}") for c in acts]
            if cfg.get("count_rows"):
                mets.append(("__count__", ch))
            best, why = _best_metric(ch, [m[0] for m in mets])
            for c, nm in mets:
                out.append({"name": nm, "file_id": f["id"], "file": f["name"], "column": c, "role": "activity", "level": level, "channel": ch,
                            "agg": "sum", "use": c == best, "spend_column": spend, "split_by": cfg.get("split_by"),
                            "why": why if c == best else "Alternative metric for this channel"})
    # the same measure from two files: keep the one at the more detailed level
    seen: dict = {}
    for v in sorted(out, key=lambda v: (v["level"] != "hcp", v["file"])):
        k = (v["level"], v["name"])
        if v["use"] and k in seen:
            v.update(use=False, why=f"Same measure already taken from {seen[k]}")
        elif v["use"]:
            seen[k] = v["file"]
    return out


def _best_metric(channel, cols):
    if len(cols) == 1:
        return cols[0], "Number of records" if cols[0] == "__count__" else "Only metric available"
    cw = set(words(channel))
    for keys, prefs in METRIC_PREFERENCE:
        if cw & keys:
            for p in prefs:
                for c in cols:
                    if p in words(c):
                        return c, f"{p.capitalize()} is the usual measure of delivered activity for this type of channel"
    if "__count__" in cols:
        return "__count__", "Number of records"
    return cols[0], "First metric in the file"


def _period(s: pd.Series, freq: str) -> pd.Series:
    d = pd.to_datetime(s, errors="coerce", format="mixed")
    if getattr(d.dt, "tz", None) is not None:
        d = d.dt.tz_localize(None)
    d = d.dt.normalize()
    return d.dt.to_period("M").dt.to_timestamp() if freq == "month" else d - pd.to_timedelta(d.dt.weekday, unit="D")


def build(files: list[dict], variables: list[dict], opts: dict, release: bool = False) -> dict:
    """files: [{id, name, config, df}]. opts: {freq, universe, missing_sales}. release: drop each df once it is cleaned, to save memory.
    Returns {hcp: (df, meta)|None, dma: ..., reconciliation, steps, notes, spend}."""
    freq = opts.get("freq", "month")
    files, steps, notes = link_details(files)
    cleaned = {}
    for f in files:
        if f["config"]["kind"] == "ignore":
            continue
        d, log = clean(f.pop("df") if release else f["df"], f["config"])
        cleaned[f["id"]] = (f, d)
        steps += [{"file": f["name"], **x} for x in log]
    of = lambda kind: [(f, d) for f, d in cleaned.values() if f["config"]["kind"] == kind]

    # --- market names, ZIP map, HCP and market attributes
    name2dma, zip2dma = {}, {}
    dma_attrs, hcp_attrs = [], []
    for f, d in of("dma_master") + of("geo_map"):
        c = f["config"]
        code, nm, z = _one(c, "dma_id"), _one(c, "dma_name"), _one(c, "zip")
        if code and nm:
            name2dma.update(dict(zip(name_key(d[nm]), key(d[code]))))
        if z and code:
            t = pd.DataFrame({"z": key(d[z]), "d": key(d[code])}).dropna().drop_duplicates()
            multi = t["z"].duplicated(keep=False).sum()
            if multi:
                notes.append({"level": "warn", "text": f"{f['name']}: {t.loc[t['z'].duplicated(keep=False), 'z'].nunique()} ZIP codes map to more than one market. The first market is used."})
            zip2dma.update(dict(zip(t["z"][::-1], t["d"][::-1])))
        if f["config"]["kind"] == "dma_master" and (code or nm):
            a = d.copy(); a["_e"] = key(d[code]) if code else key(d[nm])
            if a["_e"].duplicated().any():
                notes.append({"level": "warn", "text": f"{f['name']} lists some markets more than once. The first row is used."})
            keep = _by_role(c, "attribute") + _by_role(c, "size") + ([nm] if nm else [])
            dma_attrs.append(a.drop_duplicates("_e").set_index("_e")[keep].rename(columns=slug))
    for f, d in cleaned.values():                   # any file with both a code and a name helps the others join
        code, nm = _one(f["config"], "dma_id"), _one(f["config"], "dma_name")
        if code and nm:
            for a, b in d[[nm, code]].dropna().drop_duplicates().itertuples(index=False):
                name2dma.setdefault(name_key(pd.Series([a]))[0], key(pd.Series([b]))[0])
    hcp2dma = {}
    for f, d in cleaned.values():
        c = f["config"]
        h, z = _one(c, "hcp_id"), _one(c, "dma_id")
        if h and z and f["config"]["kind"] != "hcp_master":
            t = pd.DataFrame({"h": key(d[h]), "z": key(d[z])}).dropna().drop_duplicates()
            moved = t.loc[t["h"].duplicated(), "h"].nunique()
            if moved:
                notes.append({"level": "warn", "text": f"{f['name']}: {moved:,} HCPs appear in more than one market. The first one is used."})
            for a, b in zip(t["h"][::-1], t["z"][::-1]):
                if hcp2dma.setdefault(a, b) != b and not moved:
                    notes.append({"level": "warn", "text": f"{f['name']} puts some HCPs in a different market from another file."}); break
    for f, d in of("hcp_master"):
        c = f["config"]
        a = d.copy(); a["_e"] = key(d[_one(c, "hcp_id")])
        if a["_e"].duplicated().any():
            notes.append({"level": "warn", "text": f"{f['name']} lists {int(a['_e'].duplicated().sum()):,} HCPs more than once. The first row is used, so joins cannot multiply sales."})
        a = a.drop_duplicates("_e").set_index("_e")
        code, nm, z = _one(c, "dma_id"), _one(c, "dma_name"), _one(c, "zip")
        m = key(a[code]) if code else name_key(a[nm]).map(name2dma) if nm else key(a[z]).map(zip2dma) if z else None
        if m is not None:
            hcp2dma.update(m.dropna().to_dict())
            if m.isna().any():
                notes.append({"level": "warn", "text": f"{int(m.isna().sum()):,} HCPs in {f['name']} have no market."})
        hcp_attrs.append(a[_by_role(c, "attribute") + _by_role(c, "size")].rename(columns=slug))

    def ent(f, d, level):
        c = f["config"]
        if level == "hcp":
            return key(d[_one(c, "hcp_id")])
        code, nm, z = _one(c, "dma_id"), _one(c, "dma_name"), _one(c, "zip")
        if code:
            return key(d[code])
        if nm:
            return name_key(d[nm]).map(name2dma) if name2dma else name_key(d[nm])
        return key(d[z]).map(zip2dma)

    # --- aggregate each chosen variable to its own level and period
    long: dict[tuple, pd.Series] = {}
    info: dict[tuple, dict] = {}
    spend: dict[str, pd.Series] = {}
    var_channel: dict[str, str] = {}
    chosen = [v for v in variables if v.get("use")]
    names = [(v["level"], v["name"]) for v in chosen]
    if len(set(names)) != len(names):
        dup = sorted({n for _, n in names if names.count((_, n)) > 1})
        raise ValueError(f"Two selected variables share a name: {', '.join(dup)}. Rename or deselect one.")
    spend_done = set()
    for v in chosen:
        if v["file_id"] not in cleaned:
            raise ValueError(f"The file behind '{v['name']}' is no longer in use. Refresh the variable list.")
        f, d = cleaned[v["file_id"]]
        date = _one(f["config"], "date")
        if not date:
            raise ValueError(f"{f['name']} has no date. Tag a date column, or add the event table that holds the dates.")
        e, p = ent(f, d, v["level"]), _period(d[date], freq)
        x = pd.Series(1.0, index=d.index) if v["column"] == "__count__" else d[v["columns"]].apply(pd.to_numeric, errors="coerce").sum(axis=1, min_count=1) if v.get("columns") else pd.to_numeric(d[v["column"]], errors="coerce")
        parts = [(v["name"], pd.Series(True, index=d.index))]
        if v.get("split_by") and v["role"] == "activity":
            parts = [(f"{v['name']}_{slug(g)}", d[v["split_by"]] == g) for g in d[v["split_by"]].dropna().unique()]
        for nm, mask in parts:
            t = pd.DataFrame({"e": e[mask], "p": p[mask], "x": x[mask]})
            total = float(t["x"].sum())
            lost_id = float(t.loc[t["e"].isna() | t["p"].isna(), "x"].sum())
            g = t.dropna(subset=["e", "p"]).groupby(["e", "p"])["x"]
            long[(v["level"], nm)] = g.mean() if v["agg"] == "mean" and v["role"] == "activity" and v["level"] == "hcp" else g.sum(min_count=1)
            info[(v["level"], nm)] = {"role": v["role"], "agg": v["agg"], "file": f["name"], "source_total": total, "lost_no_key": lost_id,
                                      "blank": int(t["x"].isna().sum()), "rate": bool(set(words(nm)) & RATE_WORDS)}
            if v["role"] == "activity":
                var_channel[nm] = v["channel"]
                sc = v.get("spend_column")
                if sc and nm not in spend and (v["file_id"], sc, nm) not in spend_done:
                    cost = pd.to_numeric(d[sc], errors="coerce")
                    by = f["config"].get("share_spend")
                    if by:                          # one cost per event, repeated on each attendee row
                        cost = cost / d.groupby(by)[by].transform("size")
                    spend[nm] = cost[mask].groupby(p[mask]).sum()
    # spend listed by channel name in its own table
    for f, d in of("spend"):
        c = f["config"]
        cn, sc, dt = _one(c, "channel_name"), _one(c, "spend"), _one(c, "date")
        if not dt:
            notes.append({"level": "warn", "text": f"{f['name']} has no date, so its spend is not used."}); continue
        g = pd.to_numeric(d[sc], errors="coerce").groupby([d[cn].map(slug), _period(d[dt], freq)]).sum()
        for chn in g.index.get_level_values(0).unique():
            hit = [n for n, k in var_channel.items() if k == chn or n == chn or k == chn.removeprefix("dtc_").removeprefix("hcp_")]
            for n in hit:
                if n not in spend and not (len(hit) > 1):
                    spend[n] = g[chn]
            if not hit:
                notes.append({"level": "info", "text": f"Spend for '{chn}' in {f['name']} matches no selected channel."})
    if not any(i["role"] == "sales" for i in info.values()):
        raise ValueError("Select at least one sales metric.")

    # --- universe of entities and periods
    s_keys = [k for k, i in info.items() if i["role"] == "sales"]
    a_keys = [k for k, i in info.items() if i["role"] == "activity"]
    allp = pd.concat([long[k].reset_index()["p"] for k in s_keys])
    p0, p1 = allp.min(), allp.max()
    if opts.get("start"):
        p0 = max(p0, pd.Timestamp(opts["start"]))
    if opts.get("end"):
        p1 = min(p1, pd.Timestamp(opts["end"]))
    periods = pd.date_range(p0, p1, freq="MS" if freq == "month" else "7D")
    if len(periods) < 12:
        raise ValueError(f"Sales cover {len(periods)} {freq}s. At least 12 are needed to build a model.")

    def events_table():
        ev = pd.DataFrame(index=periods)
        for f, d in of("events"):
            c = f["config"]
            nm, dt, fl = _one(c, "event_name"), _one(c, "date"), _by_role(c, "event_flag")
            if not dt:
                notes.append({"level": "info", "text": f"{f['name']} describes events in words, without dates. Add them by hand in the feature step."}); continue
            pr = _period(d[dt], freq)
            if nm:
                for g, s in d.groupby(nm):
                    ev[slug(g)] = (s[fl[0]] if fl else pd.Series(1.0, index=s.index)).astype(float).groupby(pr[s.index]).max().reindex(periods).fillna(0)
            else:
                for col in fl:
                    ev[slug(col)] = d[col].astype(float).groupby(pr).max().reindex(periods).fillna(0)
        for f, d in of("combined"):
            c = f["config"]; pr = _period(d[_one(c, "date")], freq)
            for col in _by_role(c, "event_flag"):
                if slug(col) not in ev and d.groupby(pr)[col].nunique().max() == 1:
                    ev[slug(col)] = d[col].astype(float).groupby(pr).max().reindex(periods).fillna(0)
        return ev
    ev = events_table()

    recon, out = [], {"hcp": None, "dma": None}

    def assemble(level, sers, attrs, universe):
        idx = pd.MultiIndex.from_product([universe, periods], names=["entity", "period"])
        frame = pd.DataFrame(index=idx)
        for nm, (s, i) in sers.items():
            s = s.copy(); s.index.names = ["entity", "period"]
            v = s.reindex(idx)
            if i["role"] == "sales":
                gaps = int(v.isna().sum())
                if gaps and opts.get("missing_sales") == "interpolate":
                    v = v.groupby(level=0).transform(lambda q: q.interpolate(limit_direction="both"))
                v = v.fillna(0.0)
            else:
                gaps = 0
                v = v.fillna(0.0)
            frame[nm] = v.astype(float)
            inside = float(v.sum())
            src = i["source_total"]
            known = s[s.index.get_level_values(0).isin(universe)]
            unmatched = float(s.sum() - known.sum())
            outside = float(known[~known.index.get_level_values(1).isin(periods)].sum())
            recon.append({"level": level, "variable": nm, "role": i["role"], "source_total": src, "in_dataset": inside,
                          "difference_pct": None if not src else (inside - src) / src * 100,
                          "no_key": i["lost_no_key"], "not_in_universe": unmatched, "outside_period": outside, "blank_filled": gaps,
                          "averaged": i.get("averaged", False)})
        frame = frame.reset_index()
        meas = list(sers)
        at = []
        if attrs is not None and len(attrs):
            a = attrs.reindex(universe)
            for c in a.columns:
                if c in frame:
                    continue
                if not pd.api.types.is_numeric_dtype(a[c]):
                    a[c] = a[c].astype(object).where(a[c].notna(), "Unknown").astype(str)
                frame = frame.merge(a[c].rename(c).rename_axis("entity").reset_index(), on="entity", how="left")
                at.append(c)
        for c in ev:
            if c not in frame:
                frame[c] = frame["period"].map(ev[c]).astype(float)
        meta = {"level": level, "entity": "entity", "period": "period", "measures": meas, "attributes": at, "events": [c for c in ev if c not in meas],
                "sales": [n for n in meas if sers[n][1]["role"] == "sales"], "channels": [n for n in meas if sers[n][1]["role"] == "activity"],
                "native": [n for n in meas if sers[n][1].get("native", True)], "rates": [n for n in meas if sers[n][1].get("rate")],
                "freq": freq, "spend": {n: [float(z) for z in spend[n].reindex(periods).fillna(0)] for n in meas if n in spend},
                "periods": [str(x.date()) for x in periods], "entities": len(universe)}
        return frame, meta

    hk = [k for k in long if k[0] == "hcp"]
    if any(info[k]["role"] == "sales" for k in hk):
        sold = pd.Index(sorted(set().union(*[set(long[k].index.get_level_values(0)) for k in hk if info[k]["role"] == "sales"])))
        universe = sold
        if opts.get("universe") == "all":
            universe = pd.Index(sorted(set(sold).union(*[set(long[k].index.get_level_values(0)) for k in hk])))
        attrs = pd.concat(hcp_attrs, axis=1) if hcp_attrs else None
        comb = _combined_attrs(of("combined") + of("sales"), "hcp", key)
        if comb is not None:
            attrs = comb if attrs is None else attrs.join(comb[[c for c in comb if c not in attrs]], how="outer")
        sers = {k[1]: (long[k], {**info[k], "native": True}) for k in hk}
        frame, meta = assemble("hcp", sers, attrs, universe)
        if hcp2dma:
            frame["dma"] = frame["entity"].map(hcp2dma)
            miss = int(frame.drop_duplicates("entity")["dma"].isna().sum())
            if miss:
                notes.append({"level": "warn", "text": f"{miss:,} HCPs have no market. They stay in the HCP dataset, and their sales are left out of the market dataset."})
            frame["dma"] = frame["dma"].fillna("UNMAPPED").astype(str)
            meta["attributes"].append("dma")
        out["hcp"] = (frame, meta)

    # --- market level: native market files plus HCP measures rolled up
    native = {k[1]: (long[k], {**info[k], "native": True}) for k in long if k[0] == "dma"}
    rolled = {}
    if out["hcp"] and hcp2dma:
        h = out["hcp"][0]
        h = h[h["dma"] != "UNMAPPED"]
        g = h.groupby(["dma", "period"])[out["hcp"][1]["measures"]].sum()
        for n in out["hcp"][1]["measures"]:
            if n not in native:
                rolled[n] = (g[n], {**info[("hcp", n)], "native": False, "source_total": float(out["hcp"][0][n].sum()), "lost_no_key": 0.0})
    sers = {**rolled, **native}
    if any(i["role"] == "sales" for _, i in sers.values()) and any(i["role"] == "activity" for _, i in sers.values()) and (native or rolled):
        universe = pd.Index(sorted(set().union(*[set(s.index.get_level_values(0)) for s, i in sers.values() if i["role"] == "sales"])))
        attrs = pd.concat(dma_attrs, axis=1) if dma_attrs else None
        comb = _combined_attrs(of("combined") + of("sales"), "dma", key)
        if comb is not None:
            attrs = comb if attrs is None else attrs.join(comb[[c for c in comb if c not in attrs]], how="outer")
        if out["hcp"] and hcp2dma:
            cnt = h.drop_duplicates("entity").groupby("dma").size().rename("modelled_hcps").astype(float)
            attrs = cnt.to_frame() if attrs is None else attrs.join(cnt, how="left")
        same = []
        for n in native:
            if ("hcp", n) in info and info[("hcp", n)]["role"] == "sales":
                a, b = float(g[n].sum()), float(native[n][0].sum())
                gap = abs(a / b - 1) * 100 if b else 0.0
                if gap < 0.5:
                    same.append(n)
                else:
                    notes.append({"level": "warn", "text": f"{n} comes in both HCP and market files, and the totals differ by {gap:.1f}%: {a:,.0f} from HCPs and {b:,.0f} from markets. Check which one is complete."})
        if same:
            notes.append({"level": "info", "text": f"{', '.join(same)} {'come' if len(same) > 1 else 'comes'} in both HCP and market files with the same totals. They are the same sales and are never added together."})
        out["dma"] = assemble("dma", sers, attrs, universe)
    if any(i["role"] == "activity" for _, i in native.values()) and not out["dma"]:
        notes.append({"level": "warn", "text": "The market channels cannot be modelled yet, because no sales have a market. Add a market code to one HCP file, or add a ZIP to market file."})
    if not out["hcp"] and not out["dma"]:
        raise ValueError("No dataset could be built. Check that a sales file and at least one channel share an HCP or market key.")
    for r in recon:
        d = r["difference_pct"]
        r["status"] = "pass" if d is None or abs(d) < 0.1 else "review" if abs(d) < 2 else "fail"
    nosp = [n for n in var_channel if n not in spend]
    if nosp:
        notes.append({"level": "info", "text": f"No spend found for {', '.join(nosp)}. ROI needs spend: add it in Results."})
    return {**out, "reconciliation": recon, "steps": steps, "notes": notes}


def _combined_attrs(items, level, key):
    parts = []
    for f, d in items:
        c = f["config"]
        is_h = bool(_by_role(c, "hcp_id"))
        if (level == "hcp") != is_h:
            continue
        id_ = _one(c, "hcp_id" if is_h else "dma_id") or _one(c, "dma_name")
        cols = _by_role(c, "attribute") + _by_role(c, "size") + ([] if is_h or not _one(c, "dma_name") else [_one(c, "dma_name")])
        if cols:
            parts.append(d.assign(_e=key(d[id_])).drop_duplicates("_e").set_index("_e")[cols].rename(columns=slug))
    return pd.concat(parts, axis=1) if parts else None
