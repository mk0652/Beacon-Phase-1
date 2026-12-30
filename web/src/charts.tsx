import { ReactNode, useState } from "react";
import { Area, AreaChart, CartesianGrid, Line, LineChart, ReferenceArea, ReferenceDot, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { big, month, nice, num, pct } from "./api";

export const C = { blue: "#257de0", orange: "#f47230", green: "#00b894", violet: "#6a4ce2", base: "#a9b0be", ink: "#191919", mute: "#666666", grid: "#e7e7e7", axis: "#c2c2c2" };
export const LV: Record<string, string> = { hcp: C.blue, dma: C.orange };
const ax = { tick: { fontSize: 11, fill: C.mute }, tickLine: false, axisLine: { stroke: C.axis } };
const grid = <CartesianGrid vertical={false} stroke={C.grid} />;

export const Legend = ({ items }: { items: [string, string, boolean?][] }) => <div className="legend">{items.map(([l, c, dash]) => <span key={l}><i style={dash ? { borderTop: `2px dashed ${c}`, height: 0 } : { background: c }} />{l}</span>)}</div>;
function Tip({ active, payload, label, fmt = big, head = (x: any) => x }: any) {
  if (!active || !payload?.length) return null;
  return <div className="tip"><b>{head(label)}</b>{payload.filter((p: any) => p.value !== null && p.name).map((p: any) => <div key={p.name}><i style={{ background: p.stroke || p.color }} />{p.name}<span>{Array.isArray(p.value) ? p.value.map(fmt).join(" to ") : fmt(p.value)}</span></div>)}</div>;
}
/** Every chart can be read as a table. */
export function Fig({ title, sub, legend, table, children, right }: { title: ReactNode; sub?: ReactNode; legend?: [string, string, boolean?][]; table?: { cols: string[]; rows: any[][] }; children: ReactNode; right?: ReactNode }) {
  const [t, set] = useState(false);
  return <figure><figcaption><div><b>{title}</b>{sub && <small>{sub}</small>}</div><div className="row">{right}{table && <button type="button" className="link" onClick={() => set(!t)}>{t ? "Chart" : "Table"}</button>}</div></figcaption>
    {t && table ? <div className="scroll" style={{ maxHeight: 280 }}><table><thead><tr>{table.cols.map((c) => <th key={c}>{c}</th>)}</tr></thead><tbody>{table.rows.map((r, i) => <tr key={i}>{r.map((v, j) => <td key={j} className={typeof v === "number" ? "n" : ""}>{typeof v === "number" ? big(v) : v}</td>)}</tr>)}</tbody></table></div>
      : <>{legend && legend.length > 1 && <Legend items={legend} />}{children}</>}</figure>;
}

export type Series = { key: string; name: string; color: string; dash?: boolean };
export function Lines({ data, series, h = 240, fmt = big, x = "period", split, zero = true, band, points }: { data: any[]; series: Series[]; h?: number; fmt?: any; x?: string; split?: string; zero?: boolean; band?: [string, string]; points?: boolean }) {
  return <ResponsiveContainer width="100%" height={h}><LineChart data={data} margin={{ top: 14, right: 12, left: 0, bottom: 0 }}>{grid}
    <XAxis dataKey={x} {...ax} tickFormatter={x === "period" ? month : undefined} minTickGap={28} /><YAxis {...ax} axisLine={false} width={48} tickFormatter={fmt} domain={zero ? [0, "auto"] : ["auto", "auto"]} />
    {split && <ReferenceArea x1={split} fill="#111827" fillOpacity={0.05} label={{ value: "Held out", position: "insideTop", fontSize: 11, fill: C.mute }} />}
    {band && <ReferenceArea x1={band[0]} x2={band[1]} fill="#111827" fillOpacity={0.05} />}
    <Tooltip content={<Tip fmt={fmt} head={x === "period" ? month : undefined} />} cursor={{ stroke: C.axis }} />
    {series.map((s) => <Line key={s.key} dataKey={s.key} name={s.name} stroke={s.color} strokeWidth={2} strokeDasharray={s.dash ? "5 4" : undefined} dot={points ? { r: 3 } : false} activeDot={{ r: 4, stroke: "#fff", strokeWidth: 2 }} isAnimationActive={false} connectNulls={false} />)}
  </LineChart></ResponsiveContainer>;
}
export function Stack({ data, series, h = 280 }: { data: any[]; series: Series[]; h?: number }) {
  return <ResponsiveContainer width="100%" height={h}><AreaChart data={data} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>{grid}<XAxis dataKey="period" {...ax} tickFormatter={month} minTickGap={28} /><YAxis {...ax} axisLine={false} width={48} tickFormatter={big} />
    <Tooltip content={<Tip head={month} />} cursor={{ stroke: C.axis }} />{series.map((s) => <Area key={s.key} dataKey={s.key} name={s.name} stackId="1" stroke="#fff" strokeWidth={1.5} fill={s.color} fillOpacity={1} color={s.color} isAnimationActive={false} activeDot={false} />)}</AreaChart></ResponsiveContainer>;
}
export function Curve({ c, h = 170, price, sp }: { c: any; h?: number; price?: number | null; sp?: number }) {
  const col = LV[c.level], k = c.adjusted ? "adjusted_units" : "units";
  const bySpend = c.spend != null;
  const d = c.points.map((p: any) => ({ ...p, x: bySpend ? p.spend : p.factor * 100, v: p[k], range: [p.low, p.high] }));
  const at = d[10];
  const tip = ({ active, payload }: any) => active && payload?.length ? <div className="tip"><b>{bySpend ? "$" + big(payload[0].payload.x) + " spend" : payload[0].payload.x + "% of current activity"}</b><div>Units gained<span>{big(payload[0].payload.v)}</span></div>{!c.adjusted && <div>90% range<span>{big(payload[0].payload.low)} to {big(payload[0].payload.high)}</span></div>}{price ? <div>Value<span>${big(payload[0].payload.v * price)}</span></div> : null}</div> : null;
  return <ResponsiveContainer width="100%" height={h}><AreaChart data={d} margin={{ top: 10, right: 10, left: 0, bottom: 0 }}>{grid}<XAxis dataKey="x" type="number" domain={[0, "dataMax"]} {...ax} tickFormatter={(v: number) => (bySpend ? "$" + big(v) : v + "%")} tickCount={5} /><YAxis {...ax} axisLine={false} width={44} tickFormatter={big} />
    <Tooltip content={tip as any} cursor={{ stroke: C.axis }} />{!c.adjusted && <Area dataKey="range" stroke="none" fill={col} fillOpacity={0.14} isAnimationActive={false} activeDot={false} />}<Area dataKey="v" stroke={col} strokeWidth={2} fill="none" strokeDasharray={c.adjusted ? "5 4" : undefined} isAnimationActive={false} />
    <ReferenceDot x={at.x} y={at.v} r={5} fill={col} stroke="#fff" strokeWidth={2} />{sp !== undefined && <ReferenceLine x={sp} stroke={C.ink} strokeDasharray="3 3" />}</AreaChart></ResponsiveContainer>;
}
/** Horizontal bars with a 90% range, coloured by level. */
export function Impact({ rows, k = "impact_pct", lo = "impact_low", hi = "impact_high", fmt = (v: number) => pct(v), expected }: { rows: any[]; k?: string; lo?: string; hi?: string; fmt?: (v: number) => string; expected?: Record<string, [number, number]> }) {
  const r = rows.filter((x) => x[k] !== null && x[k] !== undefined);
  const max = Math.max(...r.flatMap((x) => [x[k], x[hi] ?? 0, expected?.[x.channel]?.[1] ?? 0]), 0.01), min = Math.min(0, ...r.map((x) => x[lo] ?? x[k]));
  const X = (v: number) => ((v - min) / (max - min)) * 100;
  return <div className="impact">{r.map((x) => <div key={x.channel} title={`${nice(x.channel)}: ${fmt(x[k])}${x[lo] != null ? ` (${fmt(x[lo])} to ${fmt(x[hi])})` : ""}`}><span>{nice(x.channel)}</span><div>
    {expected?.[x.channel] && <em style={{ left: X(expected[x.channel][0]) + "%", width: X(expected[x.channel][1]) - X(expected[x.channel][0]) + "%" }} />}
    <i style={{ left: X(Math.min(0, x[k])) + "%", width: Math.abs(X(x[k]) - X(0)) + "%", background: LV[x.level] }} />{x[lo] != null && <u style={{ left: X(x[lo]) + "%", width: X(x[hi]) - X(x[lo]) + "%" }} />}</div><b>{fmt(x[k])}</b></div>)}</div>;
}
const RAMP = ["#eef6ff", "#cce3fd", "#9cc8f9", "#66a8f0", "#3a8be4", "#1f6cc4", "#164f94", "#0e3d7e"];
export const heat = (v: number) => { const i = Math.min(7, Math.max(0, Math.floor(v * 8))); return { background: RAMP[i], color: i > 3 ? "#fff" : C.ink }; };
export const div = (v: number | null) => { if (v === null) return {}; const a = Math.min(Math.abs(v), 1); const c = v >= 0 ? [37, 125, 224] : [220, 60, 61]; return { background: `rgba(${c},${a * 0.85})`, color: a > 0.6 ? "#fff" : C.ink }; };
export function Bars({ data, h = 120, label }: { data: number[]; h?: number; label: (i: number) => string }) {
  const m = Math.max(...data, 1e-9);
  return <div className="bars" style={{ height: h }}>{data.map((v, i) => <div key={i} title={`${label(i)}: ${num(v * 100)}%`}><small>{v > 0 ? num(v * 100) + "%" : ""}</small><i style={{ height: `${(v / m) * 72}%` }} /><span>{label(i)}</span></div>)}</div>;
}
