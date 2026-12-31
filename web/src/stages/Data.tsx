import { ChevronDown, ChevronRight, FileSpreadsheet, Trash2, Upload } from "lucide-react";
import { useEffect, useState } from "react";
import { api, big, clone, month, nice, num, same } from "../api";
import { Btn, Card, Chips, Empty, Field, Note, Select, Text, Toggle, useAct, useLoad, useToast } from "../ui";

export default function Data({ wf, meta, reload, setDirty, ask }: any) {
  const { act, busy } = useAct(); const say = useToast(); const [open, setOpen] = useState(""); const [over, setOver] = useState(false);
  const [home] = useLoad(() => api("/home"), []);
  const add = (l: FileList | null) => l?.length && act("up", async () => { const f = new FormData(); [...l].forEach((x) => f.append("files", x)); const r = await api(`/workflows/${wf.id}/files`, { form: f }); await reload(); if (r.errors.length) say(r.errors.join(" "), true); });
  const used = wf.files.filter((f: any) => f.config.kind !== "ignore");
  const group = (t: string, ks: string[]) => { const l = wf.files.filter((f: any) => ks.includes(f.config.kind)); return l.length ? <div key={t}><h4 className="group">{t}</h4>{l.map((f: any) => <FileRow key={f.id} {...{ f, wf, meta, reload, setDirty, ask }} open={open === f.id} toggle={() => setOpen(open === f.id ? "" : f.id)} />)}</div> : null; };
  const lev = (f: any) => Object.values(f.config.columns).some((c: any) => c.role === "hcp_id");
  const comb = wf.files.filter((f: any) => f.config.kind === "combined");
  return <><Card>
    <label className={`drop ${over ? "over" : ""}`} onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)} onDrop={(e) => { e.preventDefault(); setOver(false); add(e.dataTransfer.files); }}><Upload size={20} /><b>{busy === "up" ? "Reading files" : "Drop files here or choose them"}</b><small>CSV, TSV or Excel · Up to 100 MB per upload. One row per prescriber or market and date. IDs keep their leading zeros.</small><input type="file" multiple hidden accept=".csv,.tsv,.txt,.xlsx,.xlsm" onChange={(e) => { add(e.target.files); e.target.value = ""; }} /></label>
    {wf.files.length === 0 && home?.demo && <p className="center">No files to hand? <button className="link" disabled={!!busy} onClick={() => act("demo", async () => { await api(`/workflows/${wf.id}/demo`, { method: "POST" }); await reload(); })}>{busy === "demo" ? "Loading" : "Load the example data"}</button>, made-up data with five HCP and five market files.</p>}</Card>
    {wf.files.length > 0 && <Card title={`${used.length} files in use`} sub="Open a file to change what it is, what each column means, and how it is cleaned.">
      {comb.length > 0 && <div><h4 className="group">Sales and channel together</h4>{comb.map((f: any) => <FileRow key={f.id} {...{ f, wf, meta, reload, setDirty, ask }} open={open === f.id} toggle={() => setOpen(open === f.id ? "" : f.id)} tag={lev(f) ? "HCP" : "Market"} />)}</div>}
      {group("Sales", ["sales"])}{group("HCP channels", ["hcp_activity", "event_details"])}{group("Market channels", ["dma_activity"])}{group("Reference and spend", ["hcp_master", "dma_master", "geo_map", "spend", "events"])}{group("Not used", ["ignore"])}</Card>}</>;
}

function FileRow({ f, wf, meta, reload, open, toggle, setDirty, tag, ask }: any) {
  const warn = f.profile.issues.filter((i: any) => i.level === "warn").length; const { act } = useAct();
  return <div className={`file ${open ? "open" : ""}`}><button className="filehead" aria-expanded={open} onClick={toggle}>{open ? <ChevronDown size={15} /> : <ChevronRight size={15} />}<FileSpreadsheet size={16} /><b>{f.name}</b><span className="tag">{f.config.channel ? nice(f.config.channel) : meta.kinds[f.config.kind]}</span>{tag && <span className="tag">{tag}</span>}<small>{num(f.rows)} rows{f.profile.date_range && `, ${month(f.profile.date_range[0])} to ${month(f.profile.date_range[1])}`}</small>{warn > 0 && <span className="rate review">{warn} to check</span>}</button><button className="icon" aria-label={`Remove ${f.name}`} onClick={() => act("d", async () => { if ((await ask(`Remove ${f.name}?`, { text: "The file and its settings are removed from this workflow. Models already fitted stay.", ok: "Remove" })) !== null) { await api(`/workflows/${wf.id}/files/${f.id}`, { method: "DELETE" }); await reload(); } })}><Trash2 size={15} /></button>
    {open && <Edit {...{ f, wf, meta, reload, setDirty }} />}</div>;
}

function Edit({ f, wf, meta, reload, setDirty }: any) {
  const [c, set] = useState(() => clone(f.config)); const { act, busy } = useAct(); const [vals, setVals] = useState<any>({});
  const [pv] = useLoad(() => api(`/workflows/${wf.id}/files/${f.id}/preview`), [f.id]);
  useEffect(() => { set(clone(f.config)); }, [f.config]);
  const dirty = !same(c, f.config); useEffect(() => { setDirty(dirty); return () => setDirty(false); }, [dirty]);
  const ed = (g: (x: any) => void) => { const n = clone(c); g(n); set(n); };
  const cat = Object.keys(c.columns).filter((k) => ["category", "attribute"].includes(c.columns[k].role)); const act2 = ["hcp_activity", "dma_activity", "combined"].includes(c.kind);
  const load = (col: string) => !vals[col] && api(`/workflows/${wf.id}/files/${f.id}/preview?column=${encodeURIComponent(col)}`).then((r) => setVals((v: any) => ({ ...v, [col]: r.values })));
  useEffect(() => { c.filters.forEach((x: any) => load(x.column)); }, [c.filters.length]);
  return <div className="filebody">
    {f.profile.issues.map((i: any, k: number) => <Note key={k} kind={i.level}>{i.text}</Note>)}
    <div className="grid4"><Field label="File type"><Select value={c.kind} onChange={(v) => ed((x) => { x.kind = v; })} options={Object.entries(meta.kinds) as any} /></Field>{act2 && <Field label="Channel name"><Text value={c.channel} onChange={(v: string) => ed((x) => { x.channel = v; })} /></Field>}
      {act2 && c.kind !== "combined" && <Field label="Split into separate channels by" hint="Each value becomes its own channel."><Select value={c.split_by || ""} onChange={(v) => ed((x) => { x.split_by = v || null; })} options={[["", "Do not split"], ...cat.map((k) => [k, nice(k)] as [string, string])]} /></Field>}
      <Field label="Duplicates"><Select value={c.dedupe || ""} onChange={(v) => ed((x) => { x.dedupe = v || null; })} options={[["", "Keep every row"], ["__row__", "Drop rows that match exactly"], ...Object.keys(c.columns).filter((k) => c.columns[k].role === "row_id").map((k) => [k, `One row per ${nice(k)}`] as [string, string])]} /></Field></div>
    {act2 && <Toggle on={c.count_rows} onChange={(v) => ed((x) => { x.count_rows = v; })} label="Offer the number of rows as a metric, for example one row per call" />}
    <h4>Rows to keep</h4>{c.filters.map((q: any, i: number) => <div className="filter" key={i}><b>{nice(q.column)}</b><Chips all={(vals[q.column] || q.keep.map((v: string) => ({ value: v }))).map((v: any) => v.value).filter((v: any) => v !== null)} value={q.keep.map(String)} onChange={(v) => ed((x) => { x.filters[i].keep = v; })} /><button className="icon" aria-label="Remove filter" onClick={() => ed((x) => x.filters.splice(i, 1))}><Trash2 size={14} /></button></div>)}
    <Select value="" onChange={(v) => { if (v) act("f", async () => { const r = await api(`/workflows/${wf.id}/files/${f.id}/preview?column=${encodeURIComponent(v)}`); setVals({ ...vals, [v]: r.values }); ed((x) => x.filters.push({ column: v, keep: r.values.map((q: any) => q.value).filter((q: any) => q !== null) })); }); }} options={[["", "Add a filter"], ...cat.filter((k) => !c.filters.some((q: any) => q.column === k)).map((k) => [k, nice(k)] as [string, string])]} />
    {c.fixes.length > 0 && c.fixes.map((x: any, i: number) => <Note key={i}>{x.why}. Blank values are filled from the parts. <button className="link" onClick={() => ed((q) => q.fixes.splice(i, 1))}>Do not fill</button></Note>)}
    <h4>Columns</h4><div className="scroll"><table className="edit"><thead><tr><th>Column</th><th>Meaning</th><th>Why suggested</th><th className="n">Blank</th><th className="n">Distinct</th><th className="n">Total</th><th>Example</th></tr></thead><tbody>{f.profile.columns.map((k: any) => <tr key={k.name}><td><b>{k.name}</b></td><td><Select value={c.columns[k.name].role} onChange={(v) => ed((x) => { x.columns[k.name] = { role: v, why: "set by you" }; })} options={Object.entries(meta.roles) as any} /></td><td className="muted">{c.columns[k.name].why}</td><td className="n">{num(k.missing)}</td><td className="n">{num(k.distinct)}</td><td className="n">{["sales", "activity", "spend"].includes(c.columns[k.name].role) ? big(k.total) : ""}</td><td className="muted">{pv ? String(pv.rows[0]?.[pv.columns.indexOf(k.name)] ?? "") : ""}</td></tr>)}</tbody></table></div>
    <details><summary>First 50 rows</summary>{!pv ? <Empty title="Loading" /> : <div className="scroll" style={{ maxHeight: 300 }}><table><thead><tr>{pv.columns.map((x: string) => <th key={x}>{x}</th>)}</tr></thead><tbody>{pv.rows.map((r: any[], i: number) => <tr key={i}>{r.map((v, j) => <td key={j}>{v === null ? <span className="muted">blank</span> : String(v)}</td>)}</tr>)}</tbody></table></div>}</details>
    {dirty && <div className="row end"><Btn onClick={() => set(clone(f.config))}>Discard</Btn><Btn kind="primary" busy={busy === "s"} onClick={() => act("s", async () => { await api(`/workflows/${wf.id}/files/${f.id}`, { method: "PUT", body: { config: c } }); await reload(); })}>Save file settings</Btn></div>}</div>;
}
