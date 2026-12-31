import { AlertTriangle, ArrowLeft, BarChart3, Bot, Calculator, Check, Circle, Copy, History as HistoryIcon, LogOut, Plus, Save, Users } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import Admin from "./Admin";
import Agent from "./Agent";
import { api, Job, pollJob, when } from "./api";
import History from "./History";
import Data from "./stages/Data";
import DeepDive from "./stages/DeepDive";
import Features from "./stages/Features";
import Models from "./stages/Models";
import Results from "./stages/Results";
import Review from "./stages/Review";
import Setup from "./stages/Setup";
import { Btn, Empty, Field, Loading, Modal, Note, Progress, Text, Toast, useAct, useAsk, useLoad } from "./ui";

const Logo = () => <span className="logo"><i /><i /><i />Beacon</span>;

export default function App() {
  const [me, setMe] = useState<any>(undefined);
  const [toast, setToast] = useState<{ m: string; bad?: boolean } | null>(null);
  const [hash, setHash] = useState(location.hash.slice(2));
  const say = useCallback((m: string, bad?: boolean) => setToast({ m, bad }), []);
  useEffect(() => { api("/auth/me").then(setMe, () => setMe(null)); const h = () => setHash(location.hash.slice(2)), o = () => setMe(null); addEventListener("hashchange", h); addEventListener("signed-out", o); return () => { removeEventListener("hashchange", h); removeEventListener("signed-out", o); }; }, []);
  useEffect(() => { if (toast) { const t = setTimeout(() => setToast(null), toast.bad ? 9000 : 3500); return () => clearTimeout(t); } }, [toast]);
  const [a, b, c] = hash.split("/");
  return <Toast.Provider value={say}>
    {me === undefined ? <Loading /> : me === null ? <SignIn done={setMe} /> : a === "w" && b ? <Workflow key={b} id={b} stage={c || "setup"} me={me} /> : a === "admin" && me.admin ? <Shell me={me} setMe={setMe}><Admin /></Shell> : <Shell me={me} setMe={setMe}><Home /></Shell>}
    {toast && <div className={`toast ${toast.bad ? "bad" : ""}`} role={toast.bad ? "alert" : "status"} onClick={() => setToast(null)}>{toast.m}</div>}
  </Toast.Provider>;
}

function SignIn({ done }: any) {
  const [st] = useLoad(() => api("/auth/status"), []);
  const [f, set] = useState<any>({}); const { act, busy } = useAct();
  const first = st?.needs_setup;
  const go = (e: any) => { e.preventDefault(); act("go", async () => done(await api(first ? "/auth/setup" : "/auth/login", { body: { email: f.email || "", password: f.password || "", ...(first ? { name: f.name || "", code: f.code || "" } : {}) } }))); };
  return <div className="signin"><form className="card" onSubmit={go}><Logo /><h1>{first ? "Create the first administrator" : "Sign in"}</h1>
    {first && <Field label="Your name"><Text value={f.name} onChange={(v: string) => set({ ...f, name: v })} required /></Field>}
    <Field label="Email"><Text type="email" autoComplete="username" value={f.email} onChange={(v: string) => set({ ...f, email: v })} required /></Field>
    <Field label="Password" hint={first && "At least 10 characters."}><Text type="password" autoComplete={first ? "new-password" : "current-password"} value={f.password} onChange={(v: string) => set({ ...f, password: v })} required /></Field>
    {first && st.needs_code && <Field label="Setup code" hint="The SETUP_CODE set on the server."><Text value={f.code} onChange={(v: string) => set({ ...f, code: v })} required /></Field>}
    <button className="btn primary" disabled={!!busy || !st}>{first ? "Create account" : "Sign in"}</button></form></div>;
}

function Shell({ me, setMe, children }: any) {
  const [pw, setPw] = useState(false);
  return <><nav className="top"><a href="#/"><Logo /></a><div className="row">{me.admin && <a className="btn dark" href="#/admin"><Users size={15} />People and benchmarks</a>}<button className="btn dark" onClick={() => setPw(true)}>{me.name}</button><button className="btn dark" aria-label="Sign out" onClick={() => api("/auth/logout", { method: "POST" }).then(() => setMe(null))}><LogOut size={15} /></button></div></nav><main className="page">{children}</main>{pw && <Password close={() => setPw(false)} />}</>;
}
function Password({ close }: any) {
  const [f, set] = useState({ current: "", new: "" }); const { act } = useAct();
  return <Modal title="Change password" onClose={close}><form onSubmit={(e) => { e.preventDefault(); act("p", async () => { await api("/auth/password", { body: f }); close(); }); }}><Field label="Current password"><Text type="password" value={f.current} onChange={(v: string) => set({ ...f, current: v })} /></Field><Field label="New password" hint="At least 10 characters."><Text type="password" value={f.new} onChange={(v: string) => set({ ...f, new: v })} /></Field><footer><button className="btn primary">Change password</button></footer></form></Modal>;
}

function Home() {
  const [d, err, again] = useLoad(() => api("/home"), []);
  const [section, setSection] = useState<"insights" | "measure" | null>(null);
  const [measure, setMeasure] = useState<"mmm" | "mta" | "test-control" | "existing" | null>(null);
  const [open, setOpen] = useState<any>(null); const [old, setOld] = useState(false);
  const { act } = useAct();
  if (err) return <Note kind="bad">{err}</Note>;
  if (!d) return <Loading />;
  const list = d.workflows.filter((w: any) => w.archived === old);
  const activeCount = d.workflows.filter((w: any) => !w.archived && w.approved < w.stages).length;
  const completeCount = d.workflows.filter((w: any) => !w.archived && w.approved === w.stages).length;
  const reviewCount = d.workflows.filter((w: any) => !w.archived && w.stale.length > 0).length;
  const mmmWorkflows = d.workflows.filter((w: any) => !w.archived);
  return <>
    {section === null ? <section className="home-choice" aria-label="Choose a workspace">
      <div className="home-intro"><Logo /><span className="home-kicker">MARKETING MEASUREMENT, CONNECTED</span><h1>Turn measurement into better decisions.</h1><p>Explore performance and uncover what is driving results, or build a measurement workflow to answer your next business question.</p></div>
      <div className="home-destinations">
        <button className="home-destination" onClick={() => setSection("insights")}><span className="destination-icon"><BarChart3 size={23} /></span><span className="destination-copy"><b>Insights</b><small>Explore results, trends and recommendations across your measurement work.</small></span><span className="destination-arrow">→</span></button>
        <button className="home-destination" onClick={() => setSection("measure")}><span className="destination-icon"><Calculator size={23} /></span><span className="destination-copy"><b>Measure</b><small>Build and manage MMM, MTA and Test &amp; Control analyses.</small></span><span className="destination-arrow">→</span></button>
      </div>
      <div className="home-footnote">One workspace for marketing measurement and intelligence.</div>
    </section> : <>
    <div className="home-nav">
      <button onClick={() => { setSection(null); setMeasure(null); }}>← Back</button>
      <button aria-current={section === "insights" ? "page" : undefined} onClick={() => { setSection("insights"); setMeasure(null); }}>Insights</button>
      <button aria-current={section === "measure" ? "page" : undefined} onClick={() => { setSection("measure"); setMeasure(null); }}>Measure</button>
    </div>
    {section === "insights" ? <>
      <div className="hero"><div><h1>Insights</h1><p>Your marketing mix modelling workspace. Review model progress and continue an existing analysis or start a new run.</p></div><Btn kind="primary" icon={<Plus size={16} />} onClick={() => { setSection("measure"); setMeasure("mmm"); }}>Run model</Btn></div>
      <section className="insight-strip" aria-label="Workflow overview"><div><small>Active workflows</small><b>{activeCount}</b></div><div><small>Completed workflows</small><b>{completeCount}</b></div><div><small>Need review</small><b>{reviewCount}</b></div></section>
      <div className="row between"><h2>{old ? "Archived" : "Your workflows"}</h2><button className="link" onClick={() => setOld(!old)}>{old ? "Show current" : "Show archived"}</button></div>
      {list.length === 0 ? <Empty title={old ? "Nothing archived" : "No workflows yet"}>{!old && "Create one to begin. You can load the example data inside it."}</Empty> : <div className="cards">{list.map((w: any) => <article key={w.id} className="card wf"><a href={`#/w/${w.id}/${w.current}`}><small>{d.brands.find((b: any) => b.id === w.brand_id)?.name}</small><h3>{w.name}</h3><div className="meter"><i style={{ width: `${(w.approved / w.stages) * 100}%` }} /></div><p>{w.approved} of {w.stages} stages approved{w.stale.length > 0 && <span className="stale"> · {w.stale.length} to re-check</span>}</p><small>Updated {when(w.updated_at)}</small></a><footer><Btn kind="small ghost" icon={<Copy size={13} />} onClick={() => setOpen({ copy_of: w.id, name: `${w.name} (copy)`, brand_id: w.brand_id })}>Copy</Btn><Btn kind="small ghost" onClick={() => act("a", async () => { await api(`/workflows/${w.id}`, { method: "PUT", body: { archived: !w.archived } }); again(); })}>{w.archived ? "Bring back" : "Archive"}</Btn></footer></article>)}</div>}
    </> : <section className="measure-page">
      <div className="hero"><div><h1>Measure</h1><p>Choose a measurement approach to start a new analysis or continue existing work.</p></div></div>
      {!measure ? <div className="measure-grid">
        <button className="measure-card" onClick={() => setMeasure("mmm")}><span className="measure-index">01</span><h2>Marketing Mix Modelling</h2><p>Measure channel contribution, incremental impact, ROI and budget allocation.</p><b>Open MMM <span>→</span></b></button>
        <button className="measure-card" onClick={() => setMeasure("mta")}><span className="measure-index">02</span><h2>Multi-Touch Attribution</h2><p>Understand how touchpoints contribute across the customer journey.</p><b>Open MTA <span>→</span></b></button>
        <button className="measure-card" onClick={() => setMeasure("test-control")}><span className="measure-index">03</span><h2>Test &amp; Control</h2><p>Evaluate campaign or channel impact using test and control groups.</p><b>Open Test &amp; Control <span>→</span></b></button>
      </div> : <div className="measure-detail">
        <button className="link" onClick={() => setMeasure(null)}>← All measurement approaches</button>
        <h2>{measure === "mmm" ? "Marketing Mix Modelling" : measure === "mta" ? "Multi-Touch Attribution" : "Test & Control"}</h2>
        {measure === "mmm" ? <>
          <p>Start a new MMM workflow or open an existing one.</p>
          <div className="measure-actions">
            <button className="measure-action" onClick={() => setOpen({})}><span className="measure-index">01</span><h3>New workflow</h3><p>Create a new brand workspace and configure a fresh MMM analysis.</p><b>Set up new workflow →</b></button>
            <button className="measure-action" onClick={() => setMeasure("existing")}><span className="measure-index">02</span><h3>Existing workflow</h3><p>Continue an analysis, review its progress or revisit model outputs.</p><b>Browse existing workflows →</b></button>
          </div>
        </> : measure === "existing" ? <>
          <p>Select an existing MMM workflow to continue.</p>
          {mmmWorkflows.length === 0 ? <Empty title="No existing workflows">Create a new workflow to get started.</Empty> : <div className="cards">{mmmWorkflows.map((w: any) => <article key={w.id} className="card wf"><a href={`#/w/${w.id}/${w.current}`}><small>{d.brands.find((b: any) => b.id === w.brand_id)?.name}</small><h3>{w.name}</h3><p>{w.approved} of {w.stages} stages approved</p><small>Updated {when(w.updated_at)}</small></a></article>)}</div>}
        </> : <div className="measure-unavailable"><b>Not available yet</b><p>This workflow has not been implemented. MMM is currently available; MTA and Test &amp; Control will appear here when their workflows are ready.</p></div>}
      </div>}
    </section>}
    {open && <NewWorkflow d={d} start={open} close={() => setOpen(null)} />}
    </>}
  </>;
}
function NewWorkflow({ d, start, close }: any) {
  const [f, set] = useState<any>({ name: "", brand_id: d.brands[0]?.id, ...start }); const { act, busy } = useAct();
  const go = (e: any) => { e.preventDefault(); act("n", async () => { let brandId = f.brand_id; if (!brandId) { if (!f.brand_name?.trim()) throw new Error("Enter a brand name to create the workspace."); const brand = await api("/brands", { body: { name: f.brand_name.trim() } }); brandId = brand.id; } const w = await api("/workflows", { body: { name: f.name, brand_id: brandId, copy_of: f.copy_of || null } }); location.hash = `#/w/${w.id}/setup`; }); };
  return <Modal title={f.copy_of ? "Copy workflow" : "New MMM workflow"} onClose={close}><form onSubmit={go}><Field label="Workflow name"><Text value={f.name} onChange={(v: string) => set({ ...f, name: v })} required placeholder="2027 budget plan" /></Field>{d.brands.length > 0 ? <p className="muted">Brand: {d.brands.find((b: any) => b.id === f.brand_id)?.name || d.brands[0].name}</p> : <Field label="Brand name" hint="A brand workspace will be created with this workflow."><Text value={f.brand_name || ""} onChange={(v: string) => set({ ...f, brand_name: v })} required placeholder="Brand name" /></Field>}{f.copy_of && <p className="muted">Copies the files, settings and fitted models. The original stays unchanged.</p>}<footer><Btn onClick={close}>Cancel</Btn><button className="btn primary" disabled={!!busy || (!f.brand_id && !f.brand_name?.trim())}>{f.copy_of ? "Copy" : "Create"}</button></footer></form></Modal>;
}

const PAGES: any = { setup: Setup, data: Data, review: Review, features: Features, model: Models, outputs: Results, deepdive: DeepDive };
const ABOUT: any = {
  setup: "Say what the model is for. Everything later is judged against this.", data: "Add files and check how each one is read.", review: "Join the files, prove no totals were lost, and look at the trends.",
  features: "Choose the level, controls, adstock and saturation. Test any setting against the data.", model: "Build models by hand, by search or with the AI agent. Compare them and choose one.",
  outputs: "Impact, ROI, response curves and budget scenarios from the chosen model.", deepdive: "Look below the brand total, by segment, region or sub-type.",
};
const ST: any = { approved: ["Approved", <Check size={14} />], stale: ["Re-check", <AlertTriangle size={13} />], draft: ["In progress", <Circle size={8} fill="currentColor" />], none: ["Not started", <Circle size={12} />] };

function Workflow({ id, stage, me }: any) {
  const [wf, setWf] = useState<any>(null); const [meta, setMeta] = useState<any>(null); const [err, setErr] = useState("");
  const [job, setJob] = useState<Job | null>(null); const [dirty, setDirtyState] = useState(false); const [panel, setPanel] = useState(innerWidth > 1180); const [hist, setHist] = useState(false);
  const { act, busy } = useAct(); const [ask, askUi] = useAsk();
  const dref = useRef(false); const setDirty = useCallback((v: boolean) => { dref.current = v; setDirtyState(v); }, []);
  const [tick, setTick] = useState(0);
  const reload = useCallback(async () => { const w = await api(`/workflows/${id}`); setWf(w); setTick((x) => x + 1); return w; }, [id]);
  const follow = useCallback(async (jid: string, after?: () => void) => {
    const j = await pollJob(id, jid, setJob).catch((e) => ({ status: "failed", error: e.message } as Job));
    setJob(null); await reload(); after?.();
    if (j.status === "failed") throw new Error(j.error || "That did not finish.");
    return j;
  }, [id, reload]);
  const run = useCallback((r: { job: string }, after?: () => void) => { setJob({ id: r.job, kind: "", status: "queued", progress: 0, message: "Starting" }); return follow(r.job, after); }, [follow]);
  useEffect(() => { Promise.all([reload(), api("/meta").then(setMeta)]).then(([w]) => { if (w.jobs[0]) act("job", () => follow(w.jobs[0].id)); }, (e) => setErr(e.message)); }, [id]);
  useEffect(() => { const f = (e: BeforeUnloadEvent) => { if (dref.current) e.preventDefault(); }; addEventListener("beforeunload", f); return () => removeEventListener("beforeunload", f); }, []);
  if (err) return <div className="page"><Note kind="bad">{err}</Note><a href="#/">Back to workflows</a></div>;
  if (!wf || !meta) return <Loading />;
  const Page = PAGES[stage] || Setup; const s = PAGES[stage] ? stage : "setup"; const st = wf.status[s] || {};
  const go = async (to: string) => { if (dref.current && (await ask("Leave without saving?", { text: "Your edits on this page are not saved.", ok: "Leave" })) === null) return; setDirty(false); location.hash = to; };
  const save = (value: any, reason = "", at = s) => api(`/workflows/${id}/config/${at}`, { method: "PUT", body: { value, rev: wf.rev, reason } }).then(reload);
  const i = meta.stages.findIndex((x: any) => x.id === s);
  const approve = () => act("ap", async () => { const ok = st.state !== "approved"; const note = ok ? await ask(`Approve ${meta.stages[i].label.toLowerCase()}`, { label: "Note (optional)", ok: "Approve" }) : ""; if (note === null) return; await api(`/workflows/${id}/approve/${s}`, { body: { approve: ok, note } }); await reload(); if (ok && meta.stages[i + 1]) location.hash = `#/w/${id}/${meta.stages[i + 1].id}`; });
  return <div className={`work ${panel ? "with-agent" : ""}`}>
    <nav className="side"><button className="back" onClick={() => go("#/")}><ArrowLeft size={14} />All workflows</button><Logo /><div className="wfname"><small>{wf.brand}</small><b>{wf.name}</b></div>
      <ol>{meta.stages.map((x: any, k: number) => { const q = wf.status[x.id]?.state || "none"; return <li key={x.id}><button aria-current={x.id === s ? "step" : undefined} onClick={() => x.id !== s && go(`#/w/${id}/${x.id}`)}><span className={`dot ${q}`}>{q === "none" ? k + 1 : ST[q][1]}</span><span>{x.label}<small>{ST[q][0]}</small></span></button></li>; })}</ol>
      <div className="foot"><button onClick={() => setHist(true)}><HistoryIcon size={15} />History and versions</button><button onClick={() => setPanel(!panel)}><Bot size={15} />{panel ? "Hide agent" : "Show agent"}</button></div></nav>
    <main><div className="head"><div><h1>{meta.stages[i].label}</h1><p>{ABOUT[s]}</p></div><div className="row"><Btn icon={<Save size={15} />} onClick={() => act("v", async () => { const n = await ask("Save a version", { text: "Keeps every setting and the chosen model, so you can compare or go back.", label: "Name", ok: "Save", need: true }); if (n) { await api(`/workflows/${id}/versions`, { body: { name: n } }); } })}>Save version</Btn><Btn kind={st.state === "approved" ? "" : "primary"} disabled={dirty || !!job} busy={busy === "ap"} icon={st.state !== "approved" && <Check size={15} />} onClick={approve}>{st.state === "approved" ? "Reopen" : "Approve and continue"}</Btn></div></div>
      {st.state === "stale" && <Note kind="warn"><b>{st.why}.</b> Nothing here was deleted. Check this stage, run it again if needed, then approve it.</Note>}
      {st.state === "approved" && <p className="approved"><Check size={14} />Approved by {st.by}{st.note && `: ${st.note}`}</p>}
      {job && !job.kind.startsWith("agent") && <Progress job={job} />}
      <Page key={s} {...{ wf, meta, me, reload, run, job, save, setDirty, dirty, go, tick, ask }} />
      <div className="foot-space" /></main>
    {panel && <Agent key={s} {...{ wf, stage: s, meta, run, job, reload, dirty }} />}
    {hist && <History wf={wf} meta={meta} reload={reload} close={() => setHist(false)} ask={ask} />}{askUi}
  </div>;
}
