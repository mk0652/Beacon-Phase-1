import { Bot, User } from "lucide-react";
import { useState } from "react";
import { show } from "./Agent";
import { api, nice, num, pct, when } from "./api";
import { Btn, Empty, Loading, Modal, Tabs, useAct, useLoad } from "./ui";

export const PathName = ({ p }: { p: string }) => <>{p.split(".").filter((x) => !["stages", "channels", "columns"].includes(x)).map(nice).join(" › ")}</>;
const Changes = ({ c }: any) => <ul className="changes">{c.slice(0, 30).map((x: any, i: number) => <li key={i}><b><PathName p={x.path} /></b> <s>{show(x.from)}</s> <span>{show(x.to)}</span></li>)}{c.length > 30 && <li>and {c.length - 30} more</li>}</ul>;

export default function History({ wf, meta, reload, close, ask }: any) {
  const [tab, set] = useState("log"); const [stage, setStage] = useState("");
  const [log] = useLoad(() => api(`/workflows/${wf.id}/log`), []); const [vs, , again] = useLoad(() => api(`/workflows/${wf.id}/versions`), []);
  const [cmp, setCmp] = useState<any>(null); const { act, busy } = useAct();
  const lab = (s: string) => meta.stages.find((x: any) => x.id === s)?.label ?? s;
  return <Modal title="History and versions" onClose={close} wide><Tabs value={tab} onChange={set} tabs={[["log", "Decisions"], ["versions", "Versions"]]} />
    {tab === "log" ? !log ? <Loading /> : <><div className="row"><select value={stage} onChange={(e) => setStage(e.target.value)}><option value="">All stages</option>{meta.stages.map((s: any) => <option key={s.id} value={s.id}>{s.label}</option>)}</select></div><div className="log">{log.filter((l: any) => !stage || l.stage === stage).map((l: any) => <div key={l.id}><i>{l.by_agent ? <Bot size={14} /> : <User size={14} />}</i><div><b>{l.action}</b><small>{lab(l.stage)} · {l.actor} · {when(l.at)}</small>{l.reason && <p>{l.reason}</p>}{l.changes.length > 0 && <Changes c={l.changes} />}</div></div>)}</div></>
      : !vs ? <Loading /> : vs.length === 0 ? <Empty title="No saved versions">Use Save version at the top of any stage.</Empty> : <div className="log">{vs.map((v: any) => <div key={v.id}><div><b>{v.name}</b><small>{v.author} · {when(v.at)}</small>{v.note && <p>{v.note}</p>}{v.result && <p>{v.result.model}: score {num(v.result.score, 1)}, promotion {pct(v.result.promotion_pct)}. {v.result.rows.map((r: any) => `${nice(r.channel)} ${pct(r.impact_pct)}`).join(", ")}</p>}
        <div className="row"><Btn kind="small" onClick={() => act("d", async () => setCmp({ id: v.id, c: await api(`/workflows/${wf.id}/versions/${v.id}/diff`) }))}>Compare with now</Btn><Btn kind="small" busy={busy === v.id} onClick={() => act(v.id, async () => { if ((await ask(`Go back to ${v.name}?`, { text: "The settings as they are now are saved as a version first, so you can return.", ok: "Go back" })) === null) return; await api(`/workflows/${wf.id}/versions/${v.id}/restore`, { method: "POST" }); await reload(); again(); close(); })}>Go back to this</Btn></div>{cmp?.id === v.id && (cmp.c.length ? <Changes c={cmp.c} /> : <p className="muted">No settings differ.</p>)}</div></div>)}</div>}
  </Modal>;
}
