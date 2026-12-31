import { AlertTriangle, ArrowLeft, BarChart3, Bot, Calculator, Check, Circle, Copy, History as HistoryIcon, LogOut, Plus, Save, Users, Layers3, Route, FlaskConical, ArrowUpRight, Sparkles } from "lucide-react";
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

const Logo = () => <span className="logo"><span className="beacon-mark" aria-hidden="true"><i/><i/><i/><em/></span><span className="beacon-word">Beacon</span></span>;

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
    {section === null ? <section className="home-choice home-launch" aria-label="Choose a workspace">
      <div className="launch-copy">
        <div className="launch-brand"><Logo /><span className="launch-brand-line"/></div>
        <span className="home-kicker">MARKETING INSIGHTS WORKSPACE</span>
        <h1>Understand performance. <span>See what moves it.</span></h1>
        <p className="launch-description">A connected workspace to explore marketing performance, understand what drives results, and turn measurement into confident decisions.</p>
        <div className="home-destinations">
          <button className="home-destination launch-insights" onClick={() => setSection("insights")}><span className="destination-icon"><BarChart3 size={22}/></span><span className="destination-copy"><b>Insights</b><small>Explore results, performance trends and recommendations across your measurement portfolio.</small></span><span className="destination-arrow">↗</span></button>
          <button className="home-destination launch-measure" onClick={() => setSection("measure")}><span className="destination-icon"><Calculator size={22}/></span><span className="destination-copy"><b>Measure</b><small>Create and manage MMM workflows, with MTA and Test &amp; Control pathways planned.</small></span><span className="destination-arrow">↗</span></button>
        </div>
        <div className="home-footnote"><span/> Built for better marketing decisions</div>
      </div>
      <div className="launch-visual" aria-label="Beacon marketing measurement workspace preview">
        <div className="launch-glow"/>
        <div className="launch-panel">
          <div className="launch-panel-head"><Logo/><span className="launch-preview-tag">MEASUREMENT WORKSPACE</span></div>
          <div className="launch-panel-title"><small>YOUR MARKETING, IN FOCUS</small><b>Marketing, in focus.</b><span>Connect performance, measurement and action.</span></div>
          <div className="launch-chart"><div className="launch-chart-label"><span>CHANNEL PERFORMANCE</span><b>Illustrative view</b></div><div className="launch-chart-bars"><i/><i/><i/><i/><i/><i/><i/></div><div className="launch-chart-axis"><span>PAID MEDIA</span><span>OWNED</span><span>FIELD</span><span>OTHER</span></div></div>
          <div className="launch-modules"><div><span className="module-symbol"><BarChart3 size={16}/></span><b>Insights</b><small>Performance intelligence</small></div><div><span className="module-symbol"><Calculator size={16}/></span><b>Measure</b><small>MMM workflows</small></div></div>
          <div className="launch-panel-foot"><span className="launch-pulse"/> BEACON / MARKETING INSIGHTS <span>01</span></div>
        </div>
        <div className="launch-float launch-float-top"><span className="float-dot"/> MARKETING INSIGHTS WORKSPACE</div>
        <div className="launch-float launch-float-bottom"><b>One workspace.</b><span>Multiple ways to move forward.</span></div>
      </div>
    </section> : <>
    <div className="home-nav">
      <button onClick={() => { setSection(null); setMeasure(null); }}>← Back</button>
      <button aria-current={section === "insights" ? "page" : undefined} onClick={() => { setSection("insights"); setMeasure(null); }}>Insights</button>
      <button aria-current={section === "measure" ? "page" : undefined} onClick={() => { setSection("measure"); setMeasure(null); }}>Measure</button>
    </div>
    {section === "insights" ? <>
      <section className="insights-hero">
        <div className="insights-hero-copy"><span className="section-eyebrow"><Sparkles size={13}/> PERFORMANCE WORKSPACE</span><h1>Insights</h1><p>A clear view of the measurement work in motion. Track workflow health today, with cross-project intelligence and evidence-led recommendations as the next layer.</p><div className="insights-hero-actions"><Btn kind="primary" icon={<Plus size={16}/>} onClick={() => { setSection("measure"); setMeasure("mmm"); }}>Start an MMM workflow</Btn><span><Layers3 size={15}/> One place for your measurement portfolio</span></div></div>
        <div className="insights-hero-art" aria-hidden="true"><div className="insight-art-top"><span>BEACON / OVERVIEW</span><span className="art-live-dot">WORKSPACE</span></div><div className="art-bars"><i/><i/><i/><i/><i/><i/><i/><i/></div><div className="art-baseline"><span>PROJECT ACTIVITY</span><b>{d.workflows.length} workflows</b></div><div className="art-orbit orbit-one"/><div className="art-orbit orbit-two"/></div>
      </section>
      <section className="insight-strip" aria-label="Workflow overview"><div><small>Active workflows</small><b>{activeCount}</b><span>In progress</span></div><div><small>Completed workflows</small><b>{completeCount}</b><span>All stages approved</span></div><div><small>Need review</small><b>{reviewCount}</b><span>Have stages to re-check</span></div></section>
      <div className="portfolio-heading"><div><span className="section-eyebrow">YOUR WORKSPACE</span><h2>{old ? "Archived workflows" : "Measurement portfolio"}</h2><p>Pick up where you left off or create a new analysis.</p></div><button className="archive-toggle" onClick={() => setOld(!old)}>{old ? "View current workflows" : "View archived"} <ArrowUpRight size={14}/></button></div>
      {list.length === 0 ? <Empty title={old ? "Nothing archived" : "No workflows yet"}>{!old && "Create one to begin. You can load the example data inside it."}</Empty> : <div className="cards">{list.map((w: any) => <article key={w.id} className="card wf"><a href={`#/w/${w.id}/${w.current}`}><small>{d.brands.find((b: any) => b.id === w.brand_id)?.name}</small><h3>{w.name}</h3><div className="meter"><i style={{ width: `${(w.approved / w.stages) * 100}%` }} /></div><p>{w.approved} of {w.stages} stages approved{w.stale.length > 0 && <span className="stale"> · {w.stale.length} to re-check</span>}</p><small>Updated {when(w.updated_at)}</small></a><footer><Btn kind="small ghost" icon={<Copy size={13} />} onClick={() => setOpen({ copy_of: w.id, name: `${w.name} (copy)`, brand_id: w.brand_id })}>Copy</Btn><Btn kind="small ghost" onClick={() => act("a", async () => { await api(`/workflows/${w.id}`, { method: "PUT", body: { archived: !w.archived } }); again(); })}>{w.archived ? "Bring back" : "Archive"}</Btn></footer></article>)}</div>}
    </> : <section className="measure-page">
      <section className="measure-hero"><div><span className="section-eyebrow"><Layers3 size={13}/> MEASUREMENT STUDIO</span><h1>Measure</h1><p>Choose the method that matches your business question. Each workspace is designed to take you from inputs and assumptions to defensible measurement outputs.</p></div><div className="measure-hero-aside"><span className="aside-label">AVAILABLE NOW</span><b>Marketing Mix Modelling</b><small>Build, run and review an end-to-end MMM workflow.</small></div></section>
      {!measure ? <><div className="method-heading"><div><h2>Choose a measurement method</h2><p>Start with the question you need to answer.</p></div><span>03 METHODS</span></div><div className="measure-grid">
        <button className="measure-card method-ready" onClick={() => setMeasure("mmm")}><span className="method-card-top"><span className="method-icon"><BarChart3 size={22}/></span><span className="method-status ready"><i/> AVAILABLE</span></span><span className="measure-index">01 / MIX &amp; ROI</span><h2>Marketing Mix Modelling</h2><p>Quantify channel contribution, incremental impact and ROI. Explore response curves and inform budget allocation.</p><span className="method-tags"><i>Channel impact</i><i>ROI</i><i>Scenarios</i></span><b className="method-cta">Open MMM workspace <ArrowUpRight size={16}/></b></button>
        <button className="measure-card method-planned" onClick={() => setMeasure("mta")}><span className="method-card-top"><span className="method-icon"><Route size={22}/></span><span className="method-status planned">PLANNED</span></span><span className="measure-index">02 / JOURNEY &amp; TOUCHPOINTS</span><h2>Multi-Touch Attribution</h2><p>Understand how interactions contribute across the customer journey and where touchpoints assist conversion.</p><span className="method-tags"><i>Touchpoints</i><i>Journey paths</i></span><b className="method-cta">Explore method <ArrowUpRight size={16}/></b></button>
        <button className="measure-card method-planned" onClick={() => setMeasure("test-control")}><span className="method-card-top"><span className="method-icon"><FlaskConical size={22}/></span><span className="method-status planned">PLANNED</span></span><span className="measure-index">03 / INCREMENTALITY</span><h2>Test &amp; Control</h2><p>Estimate campaign lift by comparing outcomes across appropriately designed test and control groups.</p><span className="method-tags"><i>Incrementality</i><i>Lift</i></span><b className="method-cta">Explore method <ArrowUpRight size={16}/></b></button>
      </div><div className="measure-guidance"><span className="guidance-icon"><Sparkles size={18}/></span><div><b>Not sure where to start?</b><p>Use MMM for the combined impact of marketing channels over time. Use attribution to study touchpoint journeys, or test &amp; control to estimate the lift from a defined intervention.</p></div></div></> : <div className="measure-detail">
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
