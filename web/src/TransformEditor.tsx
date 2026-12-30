import { clone } from "./api";
import { Field, Num, Select } from "./ui";
export default function TransformEditor({ t, meta, on, freq = "month" }: { t: any; meta: any; on: (t: any) => void; freq?: string }) {
  const ed = (g: (x: any) => void) => { const n = clone(t); g(n); on(n); };
  const sl = (k: string, label: string, min: number, max: number, step: number, hint: string) => <div className="slider"><label><span>{label}</span><Num aria-label={label} value={t[k]} onChange={(v) => v !== null && v >= min && v <= max && ed((x) => { x[k] = v; })} /></label><input type="range" aria-label={label} min={min} max={max} step={step} value={t[k]} onChange={(e) => ed((x) => { x[k] = Number(e.target.value); })} /><small>{hint}</small></div>;
  const sat = meta.saturations[t.saturation];
  const lim: any = { p: [0.1, 1, 0.05], k: [0.05, 10, 0.05], c: [0.1, 5, 0.1], s: [0.5, 5, 0.1] };
  const say: any = { p: "Lower bends sooner", k: "Higher bends sooner", c: "Activity level giving half the effect", s: "Above 1 makes an S shape" };
  return <div className="transform"><h5>Adstock: how long the effect lasts</h5>
    {sl("alpha", "Decay kept each " + freq, 0, 0.95, 0.05, `${Math.round(t.alpha * 100)}% of the effect carries into the next ${freq}`)}{sl("window", `${freq === "month" ? "Months" : "Weeks"} of carry-over`, 0, freq === "month" ? 6 : 13, 1, "After this the effect stops")}{sl("delay", `Delay before it starts`, 0, freq === "month" ? 4 : 8, 1, t.delay ? `Starts ${t.delay} ${freq}${t.delay > 1 ? "s" : ""} later` : `Starts in the same ${freq}`)}
    <h5>Saturation: how returns flatten</h5>
    <Field label="Curve"><Select value={t.saturation} onChange={(v) => ed((x) => { x.saturation = v; x.params = Object.fromEntries(meta.saturations[v].params.map((p: any) => [p[0], p[1]])); })} options={Object.entries(meta.saturations).map(([k, v]: any) => [k, v.label])} /></Field>
    {sat.params.map(([k]: any) => { const [a, b, s] = lim[k]; return <div className="slider" key={k}><label><span>{k === "c" ? "Midpoint c" : k === "s" ? "Steepness s" : `Shape ${k}`}</span><Num aria-label={k} value={t.params[k]} onChange={(v) => v !== null && v > 0 && ed((x) => { x.params[k] = v; })} /></label><input type="range" aria-label={k} min={a} max={b} step={s} value={t.params[k]} onChange={(e) => ed((x) => { x.params[k] = Number(e.target.value); })} /><small>{say[k]}</small></div>; })}
    <Field label="Units for the curve" hint={t.scale === "typical" ? "1 means the usual level of activity, so shapes compare across channels." : "Raw units, for example calls. Use this to enter past parameters as they were."}><Select value={t.scale} onChange={(v) => ed((x) => { x.scale = v; })} options={[["typical", "Relative to usual activity"], ["raw", "Raw activity"]]} /></Field></div>;
}
