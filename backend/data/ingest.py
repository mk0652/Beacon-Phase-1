"""Read files, suggest what each file and column is, and list data problems.

Suggestions come from names and values and are only a starting point: every tag is
editable, and the data agent reviews them in context."""
from __future__ import annotations

import io
import re

import numpy as np
import pandas as pd

ROLES = {
    "hcp_id": "HCP identifier", "dma_id": "Market (DMA) code", "dma_name": "Market (DMA) name", "zip": "ZIP code",
    "date": "Date", "sales": "Sales metric", "activity": "Activity metric", "spend": "Spend",
    "attribute": "Segment / attribute", "size": "Size (population, HCP count)", "category": "Sub-type (split or filter)",
    "row_id": "Record ID", "channel_name": "Channel name", "event_name": "Event name", "event_flag": "Event flag",
    "ignore": "Ignore",
}
KINDS = {
    "sales": "Sales", "hcp_activity": "HCP channel", "dma_activity": "Market channel", "hcp_master": "HCP master",
    "dma_master": "Market master", "geo_map": "ZIP to market map", "spend": "Channel spend", "event_details": "Event table (joined to its attendees)", "events": "Market events",
    "combined": "Combined dataset", "ignore": "Not used",
}
ID_ROLES = {"hcp_id", "dma_id", "dma_name", "zip"}
SALES_WORDS = {"nbrx", "trx", "nrx", "crx", "rrx", "nts", "sales", "revenue", "units", "kits", "sensors", "prescriptions", "scripts"}
ACT_WORDS = {"calls", "call", "detail", "details", "samples", "sample", "impressions", "impression", "clicks", "click", "grps", "grp", "trps", "opens",
             "opened", "clicked", "sent", "delivered", "sessions", "visits", "views", "view", "attendance", "programs", "attendees", "quantity", "qty", "reach", "touches",
             "emails", "engagements", "rte", "sms", "events", "plays", "leads"}
SPEND_WORDS = {"spend", "cost", "investment", "usd", "budget"}
MAX_ROWS = 6_000_000


def words(name: str) -> list[str]:
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(name))
    return [w for w in re.split(r"[^a-z0-9]+", s.lower()) if w]


def slug(name: str) -> str:
    return "_".join(words(name)) or "column"


def role_from_name(name: str) -> tuple[str | None, str]:
    """Role suggested by whole words in the name (never by substrings: 'paid' is not an ID)."""
    w = words(name); ws = set(w); s = "_".join(w)
    if len(w) == 2 and w[0] in ("dma", "npi", "hcp") and w[1] in SALES_WORDS:
        return "sales", "sales already at this level"
    if s in ("npi", "npi_id", "npi_number", "hcp_id", "hcp_npi", "physician_id", "prescriber_id", "account_id"):
        return "hcp_id", "named like an HCP identifier"
    if s in ("dma", "dma_code", "dma_id", "market_code", "dma_code_through_convention", "geo_id", "geo_code"):
        return "dma_id", "named like a market code"
    if s in ("dma_name", "market", "market_name", "dma_market"):
        return "dma_name", "named like a market name"
    if ws & {"zip", "zipcode", "postal"}:
        return "zip", "named like a ZIP code"
    if ws & {"date", "month", "week", "period"} and not ws & {"flag"} or s in ("ds", "year_month"):
        return "date", "named like a date"
    if w and w[0] in ("is", "has"):
        return "category", "yes or no"
    if ws & SPEND_WORDS and not ws & {"per", "share", "pct"}:
        return "spend", "named like spend"
    if s in ("channel", "channel_name", "tactic"):
        return "channel_name", "names the channel in each row"
    if s in ("event_name", "event"):
        return "event_name", "names a market event"
    if ws & {"flag", "indicator"}:
        return "event_flag", "named like an on/off flag"
    if w and w[-1] in ("id", "key", "uuid", "guid"):
        return "row_id", "record identifier"
    if ws & {"population", "pop"} or s in ("hcp_count", "hcps", "patients", "households"):
        return "size", "size of the entity"
    if w and (w[-1] in SALES_WORDS or w[0] in SALES_WORDS):
        return "sales", "named like a sales metric"
    if ws & ACT_WORDS:
        return "activity", "named like an activity metric"
    return None, ""


TEXT_ROLES = {"hcp_id", "dma_id", "dma_name", "zip", "row_id", "channel_name", "event_name"}


def read_tables(filename: str, content: bytes) -> list[tuple[str, pd.DataFrame]]:
    """One (name, frame) per table. Identifiers are read as text so leading zeros survive."""
    low = filename.lower()
    base = re.sub(r"\.[a-z0-9]+$", "", filename.replace("\\", "/").split("/")[-1], flags=re.I)
    if low.endswith((".csv", ".tsv", ".txt")):
        sep = "\t" if low.endswith(".tsv") else ","
        for enc in ("utf-8-sig", "latin-1"):
            try:
                head = pd.read_csv(io.BytesIO(content), sep=sep, nrows=0, encoding=enc)
                break
            except UnicodeDecodeError:
                continue
        txt = {c: str for c in head.columns if role_from_name(c)[0] in TEXT_ROLES}
        df = pd.read_csv(io.BytesIO(content), sep=sep, dtype=txt, encoding=enc, nrows=MAX_ROWS + 1, low_memory=False)
        out = [(base, df)]
    elif low.endswith((".xlsx", ".xlsm")):
        sheets = pd.read_excel(io.BytesIO(content), sheet_name=None, dtype=object)
        out = []
        for sh, df in sheets.items():
            df = df.dropna(how="all").dropna(axis=1, how="all")
            if len(df) and len(df.columns) > 1:
                for c in df.columns:
                    if role_from_name(c)[0] in TEXT_ROLES:
                        df[c] = df[c].map(lambda v: None if pd.isna(v) else str(int(v)) if isinstance(v, float) and v.is_integer() else str(v))
                    else:
                        df[c] = df[c].infer_objects()
                        num = pd.to_numeric(df[c], errors="coerce")
                        if num.notna().sum() == df[c].notna().sum():
                            df[c] = num
                out.append((base if len(sheets) == 1 else f"{base}_{sh}", df))
    else:
        raise ValueError(f"{filename}: only CSV, TSV and Excel files can be read.")
    for n, df in out:
        if len(df) > MAX_ROWS:
            raise ValueError(f"{n} has more than {MAX_ROWS:,} rows. Aggregate it to one row per entity and period first.")
        if df.empty:
            raise ValueError(f"{n} has no rows.")
        df.columns = [str(c).strip() for c in df.columns]
        if len(set(df.columns)) != len(df.columns):
            raise ValueError(f"{n} has repeated column names.")
    if not out:
        raise ValueError(f"{filename} has no readable tables.")
    return out


AMBIGUOUS = {"display", "search", "sem", "website", "web", "email", "emails", "social", "video", "olv", "programmatic", "audio"}


def channel_key(filename: str) -> str:
    s = slug(re.sub(r"\.[a-z0-9]+$", "", filename, flags=re.I))
    s = re.sub(r"_(monthly|weekly|daily|sample|data|raw|file|attendees?|\d+)$", "", s)
    s = re.sub(r"^dma_(?=dtc_|hcp_)", "", s)
    for p in ("dma_", "dtc_", "hcp_", "npi_"):
        if s.startswith(p):
            rest = s[len(p):]
            if p in ("dma_", "npi_") or not set(rest.split("_")) & AMBIGUOUS:   # the audience tells two digital channels apart
                s = rest
            break
    return s


def _date_ok(s: pd.Series) -> bool:
    x = s.dropna().astype(str).head(300)
    if x.empty:
        return False
    return pd.to_datetime(x, errors="coerce", format="mixed").notna().mean() > 0.95


def status_filters(df, cols) -> list[dict]:
    out = []
    for c in cols:
        if cols[c]["role"] == "category" and "status" in words(c):
            vals = df[c].dropna().value_counts()
            good = [v for v in vals.index if re.fullmatch(r"(submitted|completed?|closed|attended|signed|delivered|done)(_vod)?", str(v), flags=re.I)]
            if good and len(good) < len(vals):
                out.append({"column": c, "keep": good, "why": "Only activity that took place"})
    return out


def suggest(filename: str, df: pd.DataFrame) -> dict:
    """Suggested configuration for one table."""
    cols: dict[str, dict] = {}
    for c in df.columns:
        role, why = role_from_name(c)
        s = df[c]
        numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        nun = s.nunique()
        if role == "date" and not _date_ok(s):
            role, why = None, ""
        if role in ("sales", "activity", "spend", "size") and not numeric:
            role, why = None, ""
        if role == "dma_id" and not numeric and s.dropna().astype(str).str.contains(r"[A-Za-z]{3}").mean() > 0.8:
            role, why = "dma_name", "holds market names"
        if role == "zip" and s.dropna().astype(str).str.fullmatch(r"\s*\d{3,5}(-\d{4}|\.0)?\s*").mean() < 0.8:
            role, why = "ignore", "does not hold ZIP codes"
        if nun == 0:
            role, why = "ignore", "empty column"
        if role is None:
            if not numeric and nun <= 60:
                role, why = ("category", f"{nun} distinct values") if nun > 1 else ("ignore", "the same value on every row")
            elif numeric and nun <= 12 and set(words(c)) & {"decile", "tier", "quintile", "segment"}:
                role, why = "attribute", "ordered group"
            else:
                role, why = "ignore", "not recognised"
        cols[c] = {"role": role, "why": why}
    roles = lambda r: [c for c in cols if cols[c]["role"] == r]
    has = lambda *r: any(roles(x) for x in r)
    for r in ("hcp_id", "dma_id", "dma_name", "zip"):           # keep the first of each identifier
        for extra in roles(r)[1:]:
            cols[extra].update(role="ignore", why="a second identifier of the same type")
    dates = roles("date")
    main = next((c for c in dates if "start" in words(c) and set(words(c)) & {"month", "week", "period"}), dates[0] if dates else None)
    for extra in dates:                             # a file may carry several dates: a period column is the one shared by all files
        if extra != main:
            cols[extra].update(role="ignore", why=f"{main} is used as the date")
    dated = has("date")
    ev = next((c for c in roles("row_id") if set(words(c)) & {"event", "program", "meeting"}), None)
    if ev and not has("hcp_id") and df[ev].is_unique and (dated or has("spend")):
        kind = "event_details"
    elif ev and has("hcp_id") and not dated:
        kind = "hcp_activity"                       # an attendee list: the event table brings the date
    elif has("event_name") and not has("hcp_id", "dma_id") or (roles("event_flag") and dated and not has("hcp_id", "dma_id", "sales", "activity")):
        kind = "events"
    elif has("hcp_id") and not dated:
        kind = "hcp_master"
    elif has("zip") and has("dma_id") and not dated and not has("hcp_id"):
        kind = "geo_map"
    elif has("dma_id", "dma_name") and not dated:
        kind = "dma_master"
    elif has("channel_name") and has("spend") and not has("hcp_id", "dma_id"):
        kind = "spend"
    elif dated and has("hcp_id", "dma_id", "dma_name", "zip"):
        s, a = len(roles("sales")), len(roles("activity"))
        kind = "combined" if s and a else "sales" if s else "hcp_activity" if has("hcp_id") else "dma_activity"
    else:
        kind = "ignore"
    if kind in ("hcp_master", "dma_master"):
        for c in cols:
            if cols[c]["role"] in ("category", "ignore", "sales", "activity") and 1 < df[c].nunique() <= 200:
                w = set(words(c))
                if not w & {"name", "address", "email", "first", "last", "phone"}:
                    cols[c].update(role="attribute", why="describes the entity")
    if kind in ("combined", "sales"):
        ent = (roles("hcp_id") or roles("dma_id") or [None])[0]
        for c in cols:
            if cols[c]["role"] == "category" and (kind == "combined" or ent and df.groupby(ent)[c].nunique().le(1).mean() > 0.98 and df[c].nunique() > 1):
                cols[c].update(role="attribute", why="describes the entity")
    for c in cols:
        if cols[c]["role"] not in ("ignore",) and cols[c]["role"] != "row_id" and set(words(c)) & {"email", "phone", "address"} and not pd.api.types.is_numeric_dtype(df[c]):
            cols[c].update(role="ignore", why="personal detail, not needed")
    cfg = {"kind": kind, "channel": channel_key(filename) if kind in ("hcp_activity", "dma_activity") or (kind == "combined" and len(roles("activity")) == 1) else None,
           "columns": cols, "filters": [], "dedupe": None, "dedupe_approved": False, "split_by": None, "count_rows": False, "fixes": [], "share_spend": None}
    # one record per row (calls, programmes): count rows when there is no usable metric
    if kind == "event_details":
        for c in roles("activity"):
            cols[c].update(role="ignore", why="a total for the event. Attendees are counted instead")
        sp = roles("spend")
        best = next((c for c in sp if not set(words(c)) & {"estimated", "planned", "budget", "forecast"}), sp[0] if sp else None)
        for c in sp:
            if c != best:
                cols[c].update(role="ignore", why=f"{best} is used as the spend")
        cfg["filters"] += status_filters(df, cols)
    if kind in ("hcp_activity", "dma_activity"):
        rid = roles("row_id")
        for c in rid:
            if df[c].nunique() > 0.9 * len(df):
                if df[c].duplicated().any() and df.duplicated().any():
                    cfg["dedupe"] = c
                break
        cfg["filters"] += status_filters(df, cols)
        # event facts repeated on every attendee row would be counted many times
        def event_of(c):
            if kind != "hcp_activity":
                return None
            return next((r for r in rid if df[r].duplicated().mean() > 0.2 and df[c].nunique() > 3 and df.groupby(r)[c].nunique().max() == 1), None)
        for c in roles("activity"):
            if event_of(c):
                cols[c].update(role="ignore", why="a total for the event, repeated on each row. Rows are counted instead")
        if not roles("activity"):
            cfg["count_rows"] = True
        sp = roles("spend")
        rep = {c: event_of(c) for c in sp}

        def already_shared(c):                      # another column is a whole multiple of this one: this is the cost per row
            for o in sp:
                x = df.loc[(df[c] > 0) & (df[o] > 0), [c, o]] if o != c else df.iloc[:0]
                q = x[o] / x[c] if len(x) else None
                if len(x) and q.mean() > 1.2 and (np.abs(q - q.round()) < 0.01 * q).mean() > 0.95:
                    return True
            return False
        alloc = [c for c in sp if "allocated" in words(c)] or [c for c in sp if rep[c] and already_shared(c)]
        actual = [c for c in sp if not set(words(c)) & {"estimated", "planned", "budget", "forecast"}]
        keep = (alloc or [c for c in actual if not rep[c]] or actual or sp)[:1]
        for c in sp:
            if c not in keep:
                cols[c].update(role="ignore", why="total cost repeated on each row, so summing it would overstate spend" if rep[c] and not rep[keep[0]] else f"{keep[0]} is used as the spend")
            elif rep[c] and c not in alloc:
                cfg["share_spend"] = rep[c]; cols[c]["why"] = f"one cost per {rep[c]}, shared equally over its rows"
    if kind in ("sales", "combined"):
        s = {("_".join(words(c))): c for c in roles("sales")}
        t = next((c for k, c in s.items() if k.endswith("trx") or k.startswith("trx")), None)
        parts = [next((c for k, c in s.items() if p in k), None) for p in ("nbrx", "crx")]
        if t and all(parts) and df[t].isna().any():
            ok = df[[t, *parts]].dropna()
            if len(ok) and (np.abs(ok[t] - ok[parts[0]] - ok[parts[1]]) < 0.02).mean() > 0.98:
                cfg["fixes"].append({"type": "sum", "column": t, "parts": parts, "why": f"{t} equals {parts[0]} + {parts[1]} wherever all are present"})
    return cfg


TOTAL_WORDS = {"total", "brand", "all", "overall", "sum"}


def sales_parts(df: pd.DataFrame, cols: list[str]) -> list[dict]:
    """Sales columns split by product: which columns add up to which total, so nothing is counted twice.
    Returns [{metric, total (column or None), parts}]."""
    fam: dict[str, list[str]] = {}
    for c in cols:
        w = [x for x in words(c) if x in SALES_WORDS]
        if w:
            fam.setdefault(w[-1], []).append(c)
    out = []
    for m, cs in fam.items():
        level = [c for c in cs if len(words(c)) == 2 and words(c)[0] in ("dma", "npi", "hcp")]
        cs = [c for c in cs if c not in level]
        if len(cs) < 3 and not (len(cs) == 2 and all(words(c) != [m] for c in cs)):
            continue
        x = df[cs].apply(pd.to_numeric, errors="coerce").fillna(0)
        total = next((c for c in cs if x[c].sum() > 0 and (words(c) == [m] or set(words(c)) & TOTAL_WORDS)), None)
        if total is None and len(cs) >= 3:
            total = next((c for c in cs if x[c].sum() > 0 and np.abs(2 * x[c] - x.sum(axis=1)).sum() < 0.01 * x[c].sum()), None)
        parts = [c for c in cs if c != total and (x[c].sum() > 0 or not set(words(c)) & TOTAL_WORDS)]
        if len(parts) >= 2:
            out.append({"metric": m, "total": total, "parts": parts})
    return out


def profile(df: pd.DataFrame, cfg: dict) -> dict:
    """Facts and problems for the file, on the current tags."""
    cols, issues = [], []
    n = len(df)
    for c in df.columns:
        s = df[c]
        info = {"name": c, "dtype": "number" if pd.api.types.is_numeric_dtype(s) else "text", "missing": int(s.isna().sum()), "distinct": int(s.nunique())}
        role = cfg["columns"].get(c, {}).get("role", "ignore")
        if info["dtype"] == "number":
            info.update(min=_f(s.min()), max=_f(s.max()), mean=_f(s.mean()), total=_f(s.sum()))
            if role in ("sales", "activity", "spend") and (s < 0).any():
                issues.append({"level": "warn", "text": f"{int((s < 0).sum()):,} negative values in {c}."})
        if role in ("sales", "activity", "spend", "date", "hcp_id", "dma_id", "dma_name", "zip") and info["missing"]:
            fixed = any(f["column"] == c for f in cfg.get("fixes", []))
            issues.append({"level": "info" if fixed else "warn", "text": f"{info['missing']:,} blank values in {c}" + (", rebuilt from its parts." if fixed else ".")})
        if role in ID_ROLES and info["dtype"] == "text":
            t = s.dropna().astype(str)
            k = int((t != t.str.strip()).sum())
            if k:
                issues.append({"level": "info", "text": f"{k:,} values of {c} have stray spaces. They are trimmed before joining."})
            t = t.str.strip()
            if t.str.upper().nunique() < t.nunique() or (t.str.contains("[a-z]", regex=True).mean() < 0.2 and t.str.contains("[a-z]", regex=True).any() and role != "dma_name"):
                issues.append({"level": "info", "text": f"{int((t != t.str.upper()).sum()):,} values of {c} differ only in upper or lower case. Case is ignored when joining."})
        cols.append(info)
    dup = int(df.duplicated().sum())
    if dup and cfg.get("dedupe") == "__row__" and cfg.get("dedupe_approved", False):
        # The user explicitly approved dropping exact full-row duplicates.
        # Do not leave a stale warning after the approved cleaning action.
        pass
    elif dup:
        if cfg.get("dedupe") == "__row__":
            detail = ", waiting for your approval to drop."
        elif cfg.get("dedupe"):
            detail = f", waiting for your approval to keep one row per {cfg['dedupe']}."
        else:
            detail = ", currently kept."
        issues.append({"level": "warn", "text": f"{dup:,} exact duplicate rows{detail}"})
    for f in cfg.get("filters", []):
        k = int((~df[f["column"]].isin(f["keep"])).sum())
        if k:
            issues.append({"level": "info", "text": f"{k:,} rows left out because {f['column']} is not {' or '.join(map(str, f['keep']))}."})
    d = [c for c, v in cfg["columns"].items() if v["role"] == "date"]
    rng = grain = None
    if d:
        x = pd.to_datetime(df[d[0]], errors="coerce", format="mixed")
        if x.isna().sum() > df[d[0]].isna().sum():
            issues.append({"level": "warn", "text": f"{int(x.isna().sum() - df[d[0]].isna().sum()):,} dates in {d[0]} could not be read."})
        rng = [str(x.min().date()), str(x.max().date())] if x.notna().any() else None
        u = np.sort(x.dropna().unique())
        gap = float(np.median(np.diff(u)) / np.timedelta64(1, "D")) if len(u) > 1 else None
        grain = None if gap is None else "month" if gap > 20 else "week" if gap > 4 else "day"
    return {"rows": n, "columns": cols, "issues": issues, "date_range": rng, "grain": grain, "duplicates": dup}


def _f(x):
    return None if pd.isna(x) else float(x)


def validate_config(df: pd.DataFrame, cfg: dict) -> dict:
    """Check a user- or agent-edited configuration."""
    if cfg.get("kind") not in KINDS:
        raise ValueError(f"Unknown file type '{cfg.get('kind')}'.")
    for c, v in cfg["columns"].items():
        if c not in df.columns:
            raise ValueError(f"Column '{c}' is not in the file.")
        if v.get("role") not in ROLES:
            raise ValueError(f"Unknown column tag '{v.get('role')}' for {c}.")
        if v["role"] in ("sales", "activity", "spend", "size", "event_flag") and not pd.api.types.is_numeric_dtype(df[c]):
            raise ValueError(f"{c} holds text, so it cannot be tagged as {ROLES[v['role']].lower()}.")
        if v["role"] == "date" and not _date_ok(df[c]):
            raise ValueError(f"{c} does not hold dates.")
    for f in cfg.get("filters", []):
        if f.get("column") not in df.columns:
            raise ValueError(f"Filter column '{f.get('column')}' is not in the file.")
    for k in ("split_by",):
        if cfg.get(k) and cfg[k] not in df.columns:
            raise ValueError(f"'{cfg[k]}' is not in the file.")
    if cfg.get("share_spend") and cfg["share_spend"] not in df.columns:
        raise ValueError(f"'{cfg['share_spend']}' is not in the file.")
    if cfg.get("dedupe") and cfg["dedupe"] != "__row__" and cfg["dedupe"] not in df.columns:
        raise ValueError(f"'{cfg['dedupe']}' is not in the file.")
    if cfg["kind"] in ("hcp_activity", "dma_activity") or cfg.get("channel"):
        cfg["channel"] = slug(cfg.get("channel") or "channel")
    return cfg
