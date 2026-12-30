"""Benchmark workbooks: read them, map channels, and hand out ranges only (never client names)."""
from __future__ import annotations

import difflib
import io

import numpy as np
import openpyxl
from sqlalchemy import select

from .data.ingest import words
from .db import Benchmark

FIELDS = {"channel": "Channel", "roi": "ROI", "mroi": "mROI", "lt_roi": "LT ROI", "audience": "Audience", "therapy_area": "Therapy area", "country": "Country", "basis": "ROI basis"}


def parse(content: bytes) -> list[dict]:
    wb = openpyxl.load_workbook(io.BytesIO(content), read_only=True, data_only=True)
    for ws in wb.worksheets:
        head = None
        rows = []
        for i, r in enumerate(ws.iter_rows(values_only=True)):
            if head is None:
                low = [str(c).strip().lower() if c is not None else "" for c in r]
                if "channel" in low and "roi" in low:
                    head = {k: low.index(v.lower()) for k, v in FIELDS.items() if v.lower() in low}
                elif i > 30:
                    break
                continue
            get = lambda k: r[head[k]] if k in head and head[k] < len(r) else None
            try:
                roi = float(get("roi"))
            except (TypeError, ValueError):
                continue
            if get("channel") and np.isfinite(roi):
                rows.append({"channel": str(get("channel")).strip(), "roi": roi, **{k: (str(get(k)).strip() if get(k) not in (None, "") else None) for k in ("audience", "therapy_area", "country", "basis")}})
        if rows:
            return rows
    raise ValueError("No sheet has the columns Channel and ROI, so no benchmarks could be read.")


def all_rows(s) -> list[dict]:
    return [r for b in s.scalars(select(Benchmark)) for r in b.rows]


SYN = {"calls": "details", "call": "details", "detailing": "details", "rte": "email", "emails": "email", "opens": "", "olv": "video", "grps": "", "clicks": "", "impressions": "",
       "sem": "search", "rep": "", "hcp": "", "dtc": "", "programs": "program", "programmes": "program", "speaker": "speaker", "samples": "sample", "television": "tv"}


def _norm(n):
    return {SYN.get(w, w) for w in words(n)} - {""}


def suggest(name: str, options: list[str]) -> str | None:
    a = _norm(name)
    best = max(options, key=lambda o: (len(a & _norm(o)) / max(len(a | _norm(o)), 1), difflib.SequenceMatcher(None, name.lower(), o.lower()).ratio()), default=None)
    return best if best and a & _norm(best) else None


def view(s, channels: list[str], cfg: dict) -> dict:
    rows = all_rows(s)
    opts = sorted({r["channel"] for r in rows})
    f = {k: v for k, v in (cfg.get("filters") or {}).items() if v and k in ("audience", "therapy_area", "country")}
    out, ranges = [], {}
    for c in channels:
        m = (cfg.get("map") or {}).get(c)
        src = "chosen" if m else "suggested"
        m = m if m is not None else suggest(c, opts)
        v = np.array([r["roi"] for r in rows if r["channel"] == m and all(r.get(k) == x for k, x in f.items())])
        q = None
        if len(v) >= 3:
            q = {"low": float(np.percentile(v, 25)), "mid": float(np.median(v)), "high": float(np.percentile(v, 75)), "n": len(v)}
            ranges[c] = q
        out.append({"channel": c, "benchmark": m or None, "source": src, "n": len(v), "range": q})
    filt = {k: sorted({r[k] for r in rows if r.get(k)})[:80] for k in ("audience", "therapy_area", "country")}
    return {"rows": out, "ranges": ranges, "options": opts, "filters": filt, "total": len(rows)}
