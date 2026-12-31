import { Bot, Check, ChevronDown, Pencil, Send, SlidersHorizontal, Sparkles, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { api, describe, nice, when } from "./api";
import { Btn, Note, Progress, useAct, useLoad } from "./ui";

export const show = (v: any): string => v === null || v === undefined || v === "" ? "nothing" : v === true ? "on" : v === false ? "off" : typeof v !== "object" ? String(v)
  : v.saturation ? describe(v) : Array.isArray(v) ? (v.length ? v.map((x) => (typeof x === "object" ? x.text || x.name || x.channel || (x.column ? `${x.column}: ${x.keep?.join(", ")}` : JSON.stringify(x)) : x)).join("; ") : "none")
    : Object.entries(v).filter(([k, x]) => x !== null && x !== "" && !["id", "channel", "variable"].includes(k)).map(([k, x]) => `${nice(k).toLowerCase()}: ${typeof x === "object" ? JSON.stringify(x) : x}`).join(", ");

const statusText = (a: any) => a.state === "connected" ? `${a.label} Connected` : a.state === "configured" ? `${a.label} Configured` : a.state === "unavailable" ? `AI Service Unavailable (${a.label})` : a.state === "off" ? "AI Agents Switched Off" : "AI Provider Not Configured";

export default function Agent({ wf, stage, meta, run, job, reload, dirty }: any) {
  const info = meta.stages.find((s: any) => s.id === stage);
  const [live, , recheck] = useLoad(() => api("/ai/status"), [stage]);
  const ai = live || meta.ai, on = ai.on;
  const [msgs, , again] = useLoad(() => api(`/workflows/${wf.id}/messages?stage=${stage}`), [wf.id, stage]);
  const [text, set] = useState("");
  const { act, busy } = useAct();
  const end = useRef<HTMLDivElement>(null);
  const prop = wf.proposals.find((p: any) => p.stage === stage);
  const working = job && job.kind === `agent:${stage}`;
  useEffect(() => { const f = end.current?.parentElement; const m = f?.querySelectorAll<HTMLElement>(".msg"); if (!f) return; const last = m?.[m.length - 1];
    f.scrollTop = working || !last ? f.scrollHeight : last.offsetTop - f.offsetTop - 8;; }, [msgs?.length, working]);
  const send = (message: string, rules = false) => act("send", async () => { await run(await api(`/workflows/${wf.id}/agent`, { body: { stage, message, use_rules: rules } }), () => { again(); recheck(); }); set(""); });
  const decide = (d: any) => act("decide", async () => { await api(`/workflows/${wf.id}/proposals/${prop.id}`, { body: { decisions: d } }); await reload(); });
  const open = prop?.items.filter((i: any) => i.status === "open") || [];
  return <aside className="agent">
    <header><Bot size={18} /><div><b>{info.agent}</b><small role="status" className={`ai ${ai.state}`}>{statusText(ai)}</small><small>{on ? `Model: ${ai.model}. You approve every change.` : "Rule-Based Checks Active"}</small></div></header>
    <div className="feed">
      {!on && <Note>{ai.problem} Until then this panel runs fixed rules over the same tests. No AI is involved, and every change still needs your approval.</Note>}
      {ai.state === "unavailable" && <Note kind="warn">{ai.problem} You can keep working by hand or run the rule-based checks.</Note>}
      {msgs?.length === 0 && !working && <p className="muted">{info.ask}</p>}
      {msgs?.map((m: any) => <div key={m.id} className={`msg ${m.role} ${m.meta.failed ? "bad" : ""}`}><small>{m.role === "user" ? m.author : m.meta.engine === "rules" ? "Rules" : m.author} · {when(m.created_at)}</small>{m.text.split(/\n{2,}/).map((p: string, i: number) => <p key={i}>{p}</p>)}{m.meta.failed && <p className="muted">No setting was changed. You can try again or run the rule-based checks.</p>}{m.meta.model && <small>{m.meta.model}{m.meta.usage ? ` · ${(m.meta.usage.input + m.meta.usage.output).toLocaleString()} tokens` : ""}{m.meta.seconds ? ` · ${Math.round(m.meta.seconds)} s` : ""}</small>}
        {m.meta.trace?.length > 0 && <section className="execution"><div className="execution-head"><b>Execution trace</b><small>{m.meta.trace.filter((t: any) => t.ok).length} of {m.meta.trace.length} steps succeeded</small></div><ol>{m.meta.trace.map((t: any, i: number) => <li key={i} className={t.ok ? "done" : "failed"}><span className="execution-mark">{t.ok ? "✓" : "!"}</span><div><b>{nice(t.tool)}</b>{Object.keys(t.input || {}).length > 0 && <code>{JSON.stringify(t.input).slice(0, 220)}</code>}</div><small>{t.ok ? "Completed" : "Failed"}</small></li>)}</ol></section>}</div>)}
      {working && <Progress job={job} />}
      {prop && open.length > 0 && <div className="prop"><header><b>{open.length} suggested {open.length === 1 ? "change" : "changes"}</b><div className="row"><Btn kind="small" disabled={dirty || !!busy} onClick={() => decide(Object.fromEntries(open.map((i: any) => [i.id, { action: "accept" }])))}>Accept all</Btn><Btn kind="small ghost" disabled={!!busy} onClick={() => decide(Object.fromEntries(open.map((i: any) => [i.id, { action: "reject" }])))}>Reject all</Btn></div></header>
        {dirty && <Note kind="warn">Save or discard your own edits first.</Note>}{open.map((i: any) => <Item key={i.id} i={i} busy={!!busy || dirty} decide={decide} />)}</div>}
      <div ref={end} />
    </div>
    <footer>
      <Btn kind="primary wide" icon={<Sparkles size={15} />} busy={busy === "send" || working} disabled={!!job} onClick={() => send("")}>{on ? "Get recommendations" : "Run rule-based checks"}</Btn>
      {on && <form onSubmit={(e) => { e.preventDefault(); if (text.trim()) send(text); }}><textarea rows={2} placeholder={stage === "model" ? "Describe a model to fit, or ask a question" : "Ask a question or request a change"} value={text} onChange={(e) => set(e.target.value)} onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); if (text.trim() && !job) send(text); } }} /><button className="btn primary" aria-label="Send" disabled={!text.trim() || !!job}><Send size={15} /></button></form>}
      {on && <button className="link" disabled={!!job} onClick={() => send("", true)}><SlidersHorizontal size={12} /> Run the rule-based checks instead</button>}
    </footer>
  </aside>;
}

function Item({ i, decide, busy }: any) {
  const [ed, setEd] = useState<string | null>(null); const [err, setErr] = useState("");
  const simple = typeof i.to !== "object";
  const accept = () => {
    if (ed === null) return decide({ [i.id]: { action: "accept" } });
    try { decide({ [i.id]: { action: "accept", value: simple ? (typeof i.to === "number" ? Number(ed) : ed) : JSON.parse(ed) } }); } catch { setErr("This is not valid. Check the brackets and quotes."); }
  };
  return <div className="item"><b>{i.label}</b>{!(i.path.endsWith("commentary")) ? <p className="chg"><s>{show(i.from)}</s> <span>{show(i.to)}</span></p> : <p className="quote">{i.to}</p>}<p>{i.reason}</p>{i.evidence && <p className="muted">{i.evidence}</p>}
    {ed !== null && (i.to?.saturation ? <TransformEdit v={JSON.parse(ed)} on={(v: any) => setEd(JSON.stringify(v))} /> : <textarea rows={simple ? 3 : 6} className={simple ? "" : "mono"} value={ed} onChange={(e) => setEd(e.target.value)} />)}{err && <p className="err">{err}</p>}
    <div className="row"><Btn kind="small primary" disabled={busy} icon={<Check size={13} />} onClick={accept}>{ed === null ? "Accept" : "Accept edited"}</Btn><Btn kind="small" icon={<Pencil size={12} />} onClick={() => setEd(ed === null ? (simple ? String(i.to) : JSON.stringify(i.to, null, i.to?.saturation ? 0 : 2)) : null)}>{ed === null ? "Edit" : "Undo edit"}</Btn><Btn kind="small ghost" icon={<X size={13} />} disabled={busy} onClick={() => decide({ [i.id]: { action: "reject" } })}>Reject</Btn></div></div>;
}
function TransformEdit({ v, on }: any) {
  return <div className="grid4 tight">{(["alpha", "window", "delay"] as const).map((k) => <label className="field" key={k}><span>{{ alpha: "Decay", window: "Window", delay: "Delay" }[k]}</span><input type="number" step={k === "alpha" ? 0.05 : 1} value={v[k]} onChange={(e) => on({ ...v, [k]: Number(e.target.value) })} /></label>)}{Object.keys(v.params).map((k) => <label className="field" key={k}><span>{v.saturation} {k}</span><input type="number" step={0.05} value={v.params[k]} onChange={(e) => on({ ...v, params: { ...v.params, [k]: Number(e.target.value) } })} /></label>)}</div>;
}
