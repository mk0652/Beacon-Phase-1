"""Fixed checks: the same tests with set thresholds, and no language model. They run only when a person asks for them,
are labelled as rules everywhere, and never stand in for an agent."""
from __future__ import annotations

import pandas as pd

from .. import results
from .. import workflow as W
from ..engine import transforms as tf
from .tools import save_run

PRIOR = [({"call", "calls", "detail", "details"}, 10, 30, "Main personal channel"), ({"sample", "samples"}, 2, 10, "Supports trial and starts"), ({"speaker", "programs"}, 0.5, 5, "Reaches few prescribers"),
         ({"tv"}, 1, 6, "Broad reach"), ({"search"}, 1, 6, "Captures existing intent"), ({"olv", "video"}, 0.5, 5, "Reach with targeting"), ({"social"}, 0.5, 5, "Reach with targeting"),
         ({"rte", "email", "emails"}, 0.5, 4, "Low cost, limited reach"), ({"display"}, 0.5, 4, "Usually modest")]


UP = {"hcp": "HCP", "dma": "DMA", "dtc": "DTC", "tv": "TV", "olv": "OLV", "rte": "RTE", "grps": "GRPs", "trx": "TRx", "nbrx": "NBRx", "npi": "NPI", "sms": "SMS"}


def nice(n: str) -> str:
    """hcp_display_impressions reads as HCP display impressions."""
    w = [UP.get(x, x) for x in str(n).split("_") if x]
    return " ".join([w[0][:1].upper() + w[0][1:], *w[1:]]) if w else str(n)


def run(t, stage: str, progress) -> str:
    """Returns the text; proposals are recorded on t."""
    return {"setup": _setup, "data": _data, "review": _review, "features": _features, "model": _model, "outputs": _outputs, "deepdive": _deepdive}[stage](t, progress)


def _setup(t, _):
    from ..data.ingest import words
    c = t.w.config["setup"]
    missing = [v for k, v in W.REQUIRED.items() if not c.get(k)]
    ask = []
    if not c["kbqs"]:
        ask.append("Which business questions must the model answer?")
    if not c["decisions"]:
        ask.append("Which decision will the results feed, and when?")
    if not c["value_per_unit"]:
        ask.append("What is one unit of the outcome worth? ROI needs it.")
    names = [x["name"] for st in t.w.config["features"]["stages"].values() for x in st["channels"]] or [f.config["channel"] for f in W.files(t.s, t.w) if f.config.get("channel")]
    have = {p["channel"] for p in results.context(t.w)["profile"]} | {p["channel"] for p in c["profile"]}
    add = []
    for n in names:
        if n in have:
            continue
        m = next((p for p in PRIOR if p[0] & set(words(n))), None)
        if m:
            add.append({"path": f"setup/profile/{n}", "label": f"Expect {nice(n)} to drive {m[1]:g}% to {m[2]:g}% of sales", "to": {"channel": n, "direction": "positive", "impact_low": m[1], "impact_high": m[2], "trend": None, "driver": m[3]},
                        "reason": "A wide, generic starting range. Replace it with what you know about the brand.", "evidence": "General rule, not from your data."})
    if add:
        t.propose_changes("Starting expectations for channels that have none.", add)
    return (f"Still needed: {', '.join(missing)}. " if missing else "The required fields are filled in. ") + (("Questions to settle: " + " ".join(ask)) if ask else "") + (f" I also drafted expected ranges for {len(add)} channels." if add else "")


def _data(t, _):
    from ..data import ingest
    items, notes = [], []
    for f in W.files(t.s, t.w):
        df = W.read_blob(f.blob)
        sug = ingest.suggest(f.name, df)
        for k, lab in (("kind", "file type"), ("dedupe", "duplicate handling"), ("filters", "row filter")):
            if sug[k] != f.config[k] and sug[k]:
                items.append({"path": f"files/{f.name}/{k}", "label": f"{f.name}: reset the {lab}", "to": sug[k], "reason": "Differs from what the names and values suggest.", "evidence": ""})
        notes += [f"{f.name}: {i['text']}" for i in f.profile["issues"] if i["level"] == "warn"]
        if f.config["kind"] == "ignore":
            notes.append(f"{f.name} is not used.")
    if items:
        t.propose_changes("Differences between the current tags and what the files suggest.", items)
    return (f"{len(items)} suggestions. " if items else "The tags match what the file and column names suggest. ") + ("To check: " + " ".join(notes) if notes else "No open data problems.")


def _review(t, _):
    b = results.build_info(t.s, t.w)
    if not b:
        return "Build the datasets first, then I can check them."
    bad = [r for r in b["reconciliation"] if r["status"] != "pass"]
    have = {n for m in b["meta"].values() for n in m["channels"]} | {v.get("channel") for v in t.w.config["review"]["variables"]}
    att = {a for m in b["meta"].values() for a in m["attributes"]}
    k = results.context(t.w)["kbqs"]
    ans = []
    for q in k:
        miss = [c for c in q.get("channels") or [] if c not in have] + ([q["dimension"]] if q.get("dimension") and q["dimension"] not in att else [])
        ans.append(f"\"{q['text']}\": " + (f"not fully, the data has no {', '.join(map(nice, miss))}." if miss else "the data has what it needs." if q.get("channels") else "link it to channels so it can be checked."))
    return (f"{len(b['reconciliation']) - len(bad)} of {len(b['reconciliation'])} totals tie to the source files. " + (f"Check {', '.join(nice(r['variable']) for r in bad)}. " if bad else "")) + " ".join(ans)


def _features(t, progress):
    items, texts = [], []
    f = t.w.config["features"]
    lv = [k for k, st in f["stages"].items() if st["enabled"]]
    chk = t.data_checks()
    for lev in lv:
        progress(0.2, f"Testing transformations for the {lev.upper()} model")
        for n, v in t.recommend_transforms(lev).items():
            cur = next(c for c in f["stages"][lev]["channels"] if c["name"] == n)["transform"]
            if v["verdict"] == "change" and v["recommended"] != cur:
                items.append({"path": f"features/stages/{lev}/channels/{n}/transform", "label": f"{nice(n)}: {tf.describe(v['recommended'])}", "to": v["recommended"], "reason": v["text"],
                              "evidence": f"Decay between {v['alpha_range'][0]:g} and {v['alpha_range'][1]:g} is supported." if v["alpha_range"] and v["alpha_range"][0] < v["alpha_range"][1] else f"Tested {v['tested']} settings." if v["alpha_range"] else ""})
            elif v["verdict"] == "no_signal":
                texts.append(f"{nice(n)} shows no clear effect with any setting.")
            else:
                texts.append(f"{nice(n)}: keep the current setting, {v['near_best_count']} of {v['tested']} fit as well.")
        for o in chk["outliers"].get(lev, []):
            if o["type"] == "extreme":              # a real burst and a data error look the same here, so a person decides
                texts.append(f"{nice(o['variable'])} has a value of {o['value']:,.0f} against {o['typical']:,.0f} at the 95th percentile. Cap it under Outliers and overlap only if it is an error.")
    if items:
        t.propose_changes("Settings the data supports better than the current ones.", items)
    return f"{len(items)} suggestion{'' if len(items) == 1 else 's'} from the grid search and outlier check. " + " ".join(texts)


def _model(t, progress):
    from .. import results as R
    done, failed = [], []
    c = R.candidate_recipes(t.w)
    for i, (name, rec, why) in enumerate(c):
        progress(0.05 + 0.85 * i / len(c), f"Fitting {name}")
        try:
            r = save_run(t.s, t.w, name, rec, "search", "Automatic search", why); t.s.commit(); done.append(r.name)
        except ValueError as e:
            failed.append(f"{name} was skipped: {e}")
    lb = [x for x in R.leaderboard(t.s, t.w) if x["status"] == "done" and x["current_data"]]
    if not lb:
        return "No model could be fitted. " + " ".join(failed)
    top = lb[0]
    nxt = f" Next is {lb[1]['name']} at {lb[1]['score']['total']}." if len(lb) > 1 else ""
    t.propose_changes("Highest score among the fitted models.", [{"path": "final_run", "label": f"Use {top['name']} as the final model", "to": top["name"], "reason": "It has the highest combined score. Check its open items before accepting.",
                                                                    "evidence": f"Score {top['score']['total']} out of 100.{nxt}"}])
    return f"Fitted {len(done)} models. {top['name']} scores highest at {top['score']['total']}.{nxt} Compare them in the table before choosing. " + " ".join(failed)


def _outputs(t, _):
    r = t.get_results()
    ch = sorted([x for x in r["rows"] if x["kind"] == "channel"], key=lambda x: -x["impact_pct"])
    s = [f"Promotion explains {r['promotion_pct']:.0f}% of sales from {pd.Timestamp(r['period'][0]):%b %Y} to {pd.Timestamp(r['period'][1]):%b %Y}, and the baseline {r['baseline_pct']:.0f}%.",
         f"The largest driver is {nice(ch[0]['channel'])} at {ch[0]['impact_pct']:.1f}% ({ch[0]['impact_low']:.1f}% to {ch[0]['impact_high']:.1f}%)."]
    m = sorted([x for x in ch if x["mroi"] is not None], key=lambda x: -x["mroi"])
    if m:
        s.append(f"The next dollar returns most in {nice(m[0]['channel'])} (marginal ROI {m[0]['mroi']:.1f}) and least in {nice(m[-1]['channel'])} ({m[-1]['mroi']:.1f}).")
        low = [nice(x["channel"]) for x in m if x["mroi"] < 1]
        if low:
            s.append(f"At the current spend the last dollar does not pay back in {', '.join(low)}.")
    weak = [nice(x["channel"]) for x in ch if x["evidence"] == "weak"]
    if weak:
        s.append(f"Evidence is weak for {', '.join(weak)}, so do not act on those results alone.")
    text = " ".join(s)
    t.propose_changes("A short factual commentary.", [{"path": "outputs/commentary", "label": "Use this text as the commentary", "to": text, "reason": "Built from the results table by fixed rules.", "evidence": ""}])
    return text


def _deepdive(t, _):
    r = results.final_or_best(t.s, t.w)
    lv = {x["spec"]["level"] for x in r.results}
    for lev, by in (("hcp", "segment"), ("dma", "region")):
        if lev in lv:
            try:
                d = t.deep_dive(lev, by, False)
            except ValueError:
                continue
            top = {}
            for x in d["rows"]:
                if x["impact_pct"] is not None and not x["sparse"]:
                    top.setdefault(x["channel"], []).append((x["impact_pct"], x["group"]))
            return f"By {by}: " + " ".join(f"{nice(c)} has its largest share in {max(v)[1]} ({max(v)[0]:.1f}%)." for c, v in top.items()) + " " + d["note"]
    return "No segment or region column is available. Pick a cut from the list."
