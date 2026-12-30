import { AlertTriangle, Check, CircleHelp, Loader2, X, XCircle } from "lucide-react";
import { createContext, ReactNode, useContext, useEffect, useRef, useState } from "react";
import { Job } from "./api";

export function Btn({ kind = "", busy, icon, children, ...p }: any) {
  return <button type="button" className={`btn ${kind}`} {...p} disabled={p.disabled || busy}>{busy ? <Loader2 className="spin" size={15} /> : icon}{children}</button>;
}
export const Card = ({ title, sub, right, children, className = "", id }: { title?: ReactNode; sub?: ReactNode; right?: ReactNode; children?: ReactNode; className?: string; id?: string }) => (
  <section className={`card ${className}`} id={id}>{(title || right) && <header><div>{title && <h3>{title}</h3>}{sub && <p>{sub}</p>}</div>{right && <div className="row">{right}</div>}</header>}{children}</section>);
export const Field = ({ label, hint, children, wide }: { label: ReactNode; hint?: ReactNode; children: ReactNode; wide?: boolean }) => <label className={`field ${wide ? "wide" : ""}`}><span>{label}</span>{children}{hint && <small>{hint}</small>}</label>;
export const Text = ({ value, onChange, area, ...p }: any) => area ? <textarea value={value ?? ""} onChange={(e) => onChange(e.target.value)} rows={3} {...p} /> : <input value={value ?? ""} onChange={(e) => onChange(e.target.value)} {...p} />;
/** Keeps what is typed while it is typed; reports a number, or null when empty. */
export function Num({ value, onChange, ...p }: { value: any; onChange: (v: number | null) => void;[k: string]: any }) {
  const [t, set] = useState(value ?? "");
  const last = useRef(value);
  useEffect(() => { if (value !== last.current) { set(value ?? ""); last.current = value; } }, [value]);
  return <input inputMode="decimal" value={t} {...p} onChange={(e) => { const s = e.target.value; set(s); const v = s.trim() === "" ? null : Number(s.replace(/,/g, "")); if (v === null || Number.isFinite(v)) { last.current = v; onChange(v); } }}
    onBlur={() => set(last.current ?? "")} />;
}
export const Select = ({ value, onChange, options, ...p }: { value: any; onChange: (v: string) => void; options: ([string, string] | string)[];[k: string]: any }) => (
  <select value={value ?? ""} onChange={(e) => onChange(e.target.value)} {...p}>{options.map((o) => { const [v, l] = Array.isArray(o) ? o : [o, o]; return <option key={v} value={v}>{l}</option>; })}</select>);
export const Toggle = ({ on, onChange, label, disabled }: { on: boolean; onChange: (v: boolean) => void; label?: ReactNode; disabled?: boolean }) => <label className="toggle"><input type="checkbox" checked={!!on} disabled={disabled} onChange={(e) => onChange(e.target.checked)} /><i />{label && <span>{label}</span>}</label>;
export const Tabs = ({ tabs, value, onChange }: { tabs: [string, ReactNode][]; value: string; onChange: (v: string) => void }) => <div className="tabs" role="tablist">{tabs.map(([k, l]) => <button type="button" role="tab" aria-selected={k === value} key={k} onClick={() => onChange(k)}>{l}</button>)}</div>;
const ICON: any = { pass: <Check size={13} />, review: <AlertTriangle size={13} />, fail: <XCircle size={13} />, na: <CircleHelp size={13} /> };
export const Rating = ({ r, label }: { r: string; label?: string }) => <span className={`rate ${r}`}>{ICON[r]}{label ?? { pass: "Pass", review: "Review", fail: "Fail", na: "Not assessed" }[r]}</span>;
export const Evidence = ({ e }: { e: string }) => <Rating r={{ strong: "pass", moderate: "review", weak: "fail" }[e] || "na"} label={{ strong: "Strong", moderate: "Moderate", weak: "Weak" }[e]} />;
export const Note = ({ kind = "info", children }: { kind?: string; children: ReactNode }) => <div className={`note ${kind}`}>{kind !== "info" && <AlertTriangle size={15} />}<div>{children}</div></div>;
export const Empty = ({ title, children }: { title: string; children?: ReactNode }) => <div className="empty"><b>{title}</b>{children}</div>;
export const Loading = ({ text = "Loading" }: { text?: string }) => <div className="empty"><Loader2 className="spin" />{text}</div>;
export const Progress = ({ job }: { job: Job }) => <div className="progress" role="status"><div><Loader2 className="spin" size={14} />{job.message || "Starting"}<span>{Math.round(job.progress * 100)}%</span></div><i><b style={{ width: `${Math.max(job.progress * 100, 3)}%` }} /></i></div>;
export const Stat = ({ label, value, sub }: { label: string; value: ReactNode; sub?: ReactNode }) => <div className="stat"><span>{label}</span><b>{value}</b>{sub && <small>{sub}</small>}</div>;

export function Modal({ title, onClose, children, wide }: { title: string; onClose: () => void; children: ReactNode; wide?: boolean }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => { const f = (e: KeyboardEvent) => e.key === "Escape" && onClose(); addEventListener("keydown", f); ref.current?.focus(); return () => removeEventListener("keydown", f); }, []);
  return <div className="scrim" onMouseDown={(e) => e.target === e.currentTarget && onClose()}><div className={`modal ${wide ? "wide" : ""}`} role="dialog" aria-label={title} tabIndex={-1} ref={ref}><header><h2>{title}</h2><button className="icon" aria-label="Close" onClick={onClose}><X size={18} /></button></header>{children}</div></div>;
}
export function useAsk() {
  const [q, set] = useState<any>(null);
  const ask = (title: string, o: { text?: string; label?: string; ok?: string; need?: boolean } = {}) => new Promise<string | null>((res) => set({ title, ...o, res }));
  const ui = q && <AskBox q={q} done={(v: string | null) => { q.res(v); set(null); }} />;
  return [ask, ui] as const;
}
function AskBox({ q, done }: any) {
  const [t, set] = useState("");
  return <Modal title={q.title} onClose={() => done(null)}><form onSubmit={(e) => { e.preventDefault(); if (!q.need || t.trim()) done(t); }}>{q.text && <p className="muted">{q.text}</p>}{q.label && <Field label={q.label}><input autoFocus value={t} onChange={(e) => set(e.target.value)} /></Field>}
    <footer><Btn onClick={() => done(null)}>Cancel</Btn><button className="btn primary" disabled={q.need && !t.trim()}>{q.ok || "OK"}</button></footer></form></Modal>;
}

export const Toast = createContext<(m: string, bad?: boolean) => void>(() => { });
export const useToast = () => useContext(Toast);
/** Runs an action, shows its error if it fails, and tracks whether it is running. */
export function useAct() {
  const toast = useToast();
  const [busy, set] = useState("");
  return { busy, act: async (k: string, f: () => Promise<any>) => { set(k); try { return await f(); } catch (e: any) { toast(e.message, true); } finally { set(""); } } };
}
export function useLoad<T = any>(f: () => Promise<T>, deps: any[]): [T | null, string, () => void] {
  const [d, set] = useState<T | null>(null); const [e, err] = useState(""); const [n, again] = useState(0);
  useEffect(() => { let on = true; err(""); f().then((x) => on && set(x), (x) => on && (err(x.message), set(null))); return () => { on = false; }; }, [...deps, n]);
  return [d, e, () => again((x) => x + 1)];
}
export const Chips = ({ all, value, onChange, label }: { all: string[]; value: string[]; onChange: (v: string[]) => void; label?: (s: string) => string }) => <div className="chips">{all.map((c) => <button type="button" key={c} aria-pressed={value.includes(c)} onClick={() => onChange(value.includes(c) ? value.filter((x) => x !== c) : [...value, c])}>{label ? label(c) : c}</button>)}</div>;
