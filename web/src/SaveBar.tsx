import { useEffect, useState } from "react";
import { clone, same } from "./api";
import { Btn, useAct } from "./ui";

/** A local copy of the stage settings. It follows the server until the person edits it. */
export function useDraft(server: any, setDirty: (v: boolean) => void) {
  const [d, set] = useState(() => clone(server)); const [base, setBase] = useState(server);
  const dirty = !same(d, base);
  useEffect(() => { if (!same(server, base)) { if (!dirty) set(clone(server)); setBase(server); } }, [server]);
  useEffect(() => { setDirty(dirty); }, [dirty]);
  useEffect(() => () => setDirty(false), []);
  const edit = (f: (x: any) => void) => set((o: any) => { const n = clone(o); f(n); return n; });
  return { d, edit, dirty, reset: () => set(clone(base)) };
}
export default function SaveBar({ dirty, reset, save, note }: { dirty: boolean; reset: () => void; save: (reason: string) => Promise<any>; note?: string }) {
  const [r, set] = useState(""); const { act, busy } = useAct();
  if (!dirty) return null;
  return <div className="savebar"><b>Unsaved changes</b>{note && <small>{note}</small>}<input placeholder="Reason (optional, kept in the history)" value={r} onChange={(e) => set(e.target.value)} /><Btn onClick={reset}>Discard</Btn><Btn kind="primary" busy={busy === "s"} onClick={() => act("s", async () => { await save(r); set(""); })}>Save changes</Btn></div>;
}
