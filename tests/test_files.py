"""Raw export layouts: event rows, repeated totals, product splits, market names."""
import numpy as np
import pandas as pd

from backend.data import ard, ingest


def cfg(name, df):
    return {"id": name, "name": name, "df": df, "config": ingest.suggest(name + ".csv", df)}


def frames():
    r = np.random.default_rng(1); m = pd.period_range("2025-04", periods=12, freq="M").astype(str) + "-01"
    g = pd.MultiIndex.from_product([[str(1000000000 + i) for i in range(40)], m], names=["npi_id", "month_start_date"]).to_frame(index=False)
    sales = g.assign(dma_code=[501 + int(x[-1]) % 4 for x in g.npi_id], alpha_trx=r.gamma(2, 1, len(g)), beta_trx=r.gamma(2, 1, len(g)), gamma_trx=r.gamma(2, 1, len(g)))
    ev = []
    for e in range(60):
        cost = float(1000 + 37 * e)
        for k in r.choice(40, 4, replace=False):
            ev.append((str(1000000000 + k), m[e % 12], f"E{e}", cost, 5 + e % 7, f"2025-0{4 + e % 6}-11"))
    ev = pd.DataFrame(ev, columns=["npi_id", "month_start_date", "event_id", "actual_cost", "actual_attendance", "event_date"])
    names = {501: "New York, NY", 502: "Dallas-Ft. Worth, TX", 503: "Boston, MA", 504: "Miami, FL"}
    disp = pd.DataFrame([(mm, d, n, 1000 + 10 * d % 7 * i, 5.0 + i) for i, mm in enumerate(m) for d, n in names.items()], columns=["month_start_date", "dma_code", "dma_name", "impressions", "spend"])
    srch = pd.DataFrame([(mm, n.replace(",", ""), 50 + i, 9.0) for i, mm in enumerate(m) for n in names.values()], columns=["date", "dma", "clicks", "spend"])
    return sales, ev, disp, srch


def test_raw_layouts():
    sales, ev, disp, srch = frames()
    fs = [cfg("npi_sales", sales), cfg("npi_speaker", ev), cfg("dma_hcp_display", disp), cfg("dma_dtc_display", disp.assign(impressions=disp.impressions * 2)), cfg("dma_dtc_paid_search", srch)]
    c = fs[1]["config"]
    assert c["count_rows"] and c["share_spend"] == "event_id" and c["columns"]["actual_attendance"]["role"] == "ignore" and c["columns"]["event_date"]["role"] == "ignore"
    assert fs[4]["config"]["columns"]["dma"]["role"] == "dma_name"
    v = ard.variable_catalogue(fs); use = {x["name"] for x in v if x["use"]}
    assert use == {"trx", "speaker", "hcp_display_impressions", "dtc_display_impressions", "dtc_paid_search_clicks"}
    r = ard.build(fs, v, {})
    assert all(x["status"] == "pass" for x in r["reconciliation"])
    h, d = r["hcp"][0], r["dma"][0]
    want = sales[["alpha_trx", "beta_trx", "gamma_trx"]].sum().sum()
    assert np.isclose(h["trx"].sum(), want) and np.isclose(d["trx"].sum(), want) and h["speaker"].sum() == len(ev)
    assert np.isclose(sum(r["hcp"][1]["spend"]["speaker"]), ev.drop_duplicates("event_id")["actual_cost"].sum())      # each event is paid for once
    assert d["dtc_paid_search_clicks"].sum() == srch["clicks"].sum()                                                   # names written differently still join


def test_event_table_joins_attendees():
    sales, ev, *_ = frames()
    att = ev[["npi_id", "event_id"]].assign(attendee_status="Attended")
    att = pd.concat([att, pd.DataFrame({"npi_id": ["1000000001"], "event_id": ["E999"], "attendee_status": ["Attended"]})])       # an unknown event
    tab = ev.drop_duplicates("event_id")[["event_id", "event_date", "month_start_date", "actual_cost", "actual_attendance"]].assign(program_type=lambda d: np.where(d.index % 2, "Live", "Virtual"), event_status="Completed")
    tab.loc[tab.event_id == "E3", "event_status"] = "Cancelled"
    tab = pd.concat([tab, tab.tail(1).assign(event_id="E500", actual_cost=700.0)])                                                 # an event nobody attended
    fs = [cfg("npi_sales", sales), cfg("npi_speaker_attendees", att), cfg("speaker_events", tab)]
    assert [f["config"]["kind"] for f in fs] == ["sales", "hcp_activity", "event_details"] and fs[1]["config"]["channel"] == "speaker"
    v = ard.variable_catalogue(fs); r = ard.build(fs, v, {})
    kept = tab[(tab.event_status == "Completed") & (tab.event_id != "E500")]
    assert r["hcp"][0]["speaker"].sum() == att.event_id.isin(kept.event_id).sum()                     # one row per attendee, the cancelled event is out
    assert np.isclose(sum(r["hcp"][1]["spend"]["speaker"]), kept.actual_cost.sum())                    # each event is paid for once
    txt = " ".join(n["text"] for n in r["notes"])
    assert "no event in speaker_events" in txt and "cost of 700" in txt
    bad = [fs[0], {**fs[1]}]
    try:
        ard.build(bad, ard.variable_catalogue(bad), {}); assert False
    except ValueError as e:
        assert "event table" in str(e)
