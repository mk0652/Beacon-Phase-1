import { Download, Hammer } from "lucide-react";
import { useEffect, useState } from "react";
import { api, big, LEVEL, month, nice, num, pct } from "../api";
import { C, Fig, Lines } from "../charts";
import SaveBar, { useDraft } from "../SaveBar";
import { Btn, Card, Empty, Field, Loading, Note, Rating, Select, Tabs, Text, Toggle, useAct, useLoad } from "../ui";

export default function Review({ wf, save, setDirty, dirty: _d, run, job, reload }: any) {
  const [cat] = useLoad(() => (wf.files.length ? api(`/workflows/${wf.id}/variables`) : Promise.resolve([])), [wf.rev]);
  const server = { ...wf.config.review, variables: cat || wf.config.review.variables };
  const { d, edit, dirty, reset } = useDraft(server, setDirty); const { act, busy } = useAct();
  if (!wf.files.length) return <Empty title="No files yet">Add files in Data files first.</Empty>;
  if (!cat) return <Loading />;
  const b = wf.build; const set = (k: string) => (v: any) => edit((x) => { x[k] = v || null; });
  const build = () => act("b", async () => { if (dirty) await save(d); await run(await api(`/workflows/${wf.id}/build`, { method: "POST" })); await reload(); });
  return <>
    <Card title="Variables" sub="One metric per channel is chosen. Switch on another if it fits the question better." right={<Btn kind="primary" icon={<Hammer size={15} />} busy={busy === "b"} disabled={!!job} onClick={build}>{b ? "Build datasets again" : "Build datasets"}</Btn>}>
      <div className="scroll"><table className="edit"><thead><tr><th>Use</th><th>Name in the model</th><th>Level</th><th>From</th><th>Type</th><th>Why</th></tr></thead><tbody>{d.variables.map((v: any, i: number) => <tr key={v.file_id + v.column} className={v.use ? "" : "off"}><td><Toggle on={v.use} onChange={(q) => edit((x) => { x.variables[i].use = q; })} /></td><td><Text value={v.name} onChange={(q: string) => edit((x) => { x.variables[i].name = q.toLowerCase().replace(/[^a-z0-9_]/g, "_"); })} /></td><td>{LEVEL[v.level]}</td><td>{v.file}<small className="muted"> {v.column === "__count__" ? "row count" : v.column}</small></td><td>{v.role === "sales" ? "Sales" : nice(v.channel)}{v.split_by && `, split by ${nice(v.split_by)}`}</td><td className="muted">{v.why}</td></tr>)}</tbody></table></div>
      <div className="grid4"><Field label="Period"><Select value={d.freq} onChange={set("freq")} options={[["month", "Month"], ["week", "Week"]]} /></Field><Field label="Prescribers to include"><Select value={d.universe} onChange={set("universe")} options={[["sales", "Those in the sales file"], ["all", "Anyone in any file"]]} /></Field><Field label="Missing sales"><Select value={d.missing_sales} onChange={set("missing_sales")} options={[["zero", "Treat as zero"], ["interpolate", "Fill from nearby periods"]]} /></Field><Field label="Start (optional)"><Text type="date" value={d.start} onChange={set("start")} /></Field><Field label="End (optional)"><Text type="date" value={d.end} onChange={set("end")} /></Field></div></Card>
    {!b ? <Empty title="Datasets not built yet">Build them to see the join check and trends.</Empty> : <Built wf={wf} b={b} />}
    <SaveBar {...{ dirty, reset }} note="Build the datasets again after saving." save={(r) => save(d, r)} /></>;
}

function Built({ wf, b }: any) {
  const lv = Object.keys(b.meta); const [lev, setLev] = useState(lv[0]); const bad = b.reconciliation.filter((r: any) => r.status !== "pass").length;
  const m = b.meta[lev];
  return <><Card title={bad ? `${bad} of ${b.reconciliation.length} totals do not tie` : `All ${b.reconciliation.length} totals tie to the source files`} sub={lv.map((k) => `${LEVEL[k]}: ${num(b.meta[k].entities)} ${k === "hcp" ? "prescribers" : "markets"} over ${b.meta[k].periods.length} ${b.meta[k].freq}s`).join(". ") + "."} right={lv.map((k) => <a key={k} className="btn small" href={`/api/workflows/${wf.id}/dataset/${k}.csv`}><Download size={13} />{LEVEL[k]} dataset</a>)}>
    {b.notes.map((n: any, i: number) => <Note key={i} kind={n.level}>{n.text}</Note>)}{b.steps.length > 0 && <Note>{b.steps.map((s: any) => `${s.file}: ${s.step} (${num(s.rows)} rows)`).join(". ")}.</Note>}
    <Tabs value={lev} onChange={setLev} tabs={lv.map((k) => [k, `${LEVEL[k]} dataset`])} />
    <div className="scroll"><table><thead><tr><th>Variable</th><th className="n">Source files</th><th className="n">After joining</th><th className="n">Difference</th><th className="n">No valid key</th><th className="n">Not in sales file</th><th className="n">Outside dates</th><th>Check</th></tr></thead><tbody>{b.reconciliation.filter((r: any) => r.level === lev).map((r: any) => <tr key={r.variable}><td>{nice(r.variable)}{lev === "dma" && !m.native.includes(r.variable) && <small className="muted"> rolled up from HCPs</small>}</td><td className="n">{num(r.source_total)}</td><td className="n">{num(r.in_dataset)}</td><td className="n">{pct(r.difference_pct, 2)}</td><td className="n">{num(r.no_key)}</td><td className="n">{num(r.not_in_universe)}</td><td className="n">{num(r.outside_period)}</td><td><Rating r={r.status} /></td></tr>)}</tbody></table></div></Card>
    <Trends wf={wf} b={b} /></>;
}
function Trends({ wf, b }: any) {
  const lv = Object.keys(b.meta); const [lev, setLev] = useState(lv[0]); const m = b.meta[lev]; const [cut, setCut] = useState(""); const [v, setV] = useState("");
  const [t, e] = useLoad(() => api(`/workflows/${wf.id}/trends?level=${lev}${cut && v ? `&by=${cut}&value=${encodeURIComponent(v)}` : ""}`), [b.id, lev, cut, v]);
  useEffect(() => { setCut(""); setV(""); }, [lev]);
  const list = m.measures.filter((x: string) => lev === "hcp" || m.native.includes(x));
  return <Card title="Trends" sub="Look for breaks, gaps and spikes before modelling." right={<><Select aria-label="Level" value={lev} onChange={setLev} options={lv.map((k) => [k, LEVEL[k]])} /><Select aria-label="Cut" value={cut} onChange={(x) => { setCut(x); setV(t?.groups[x]?.[0] || ""); }} options={[["", "Everyone"], ...Object.keys(t?.groups || {}).map((g) => [g, `By ${nice(g).toLowerCase()}`] as [string, string])]} />{cut && t?.groups[cut] && <Select aria-label="Value" value={v} onChange={setV} options={t.groups[cut]} />}</>}>
    {e ? <Note kind="bad">{e}</Note> : !t ? <Loading /> : <div className="figs">{list.map((x: string) => <Fig key={x} title={nice(x)} sub={`Total ${big(t.values[x].reduce((a: number, c: number) => a + c, 0))}`} table={{ cols: ["Period", nice(x)], rows: t.periods.map((p: string, i: number) => [month(p), t.values[x][i]]) }}><Lines h={150} data={t.periods.map((p: string, i: number) => ({ period: p, v: t.values[x][i] }))} series={[{ key: "v", name: nice(x), color: m.sales.includes(x) ? C.ink : lev === "hcp" ? C.blue : C.orange }]} /></Fig>)}</div>}</Card>;
}
