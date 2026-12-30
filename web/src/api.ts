export class ApiError extends Error { constructor(m: string, public status: number) { super(m); } }

export async function api<T = any>(path: string, opt: { method?: string; body?: any; form?: FormData } = {}): Promise<T> {
  let r: Response;
  try {
    r = await fetch("/api" + path, { method: opt.method || (opt.body !== undefined || opt.form ? "POST" : "GET"), credentials: "same-origin",
      headers: { "x-beacon": "1", ...(opt.body !== undefined ? { "content-type": "application/json" } : {}) }, body: opt.form ?? (opt.body !== undefined ? JSON.stringify(opt.body) : undefined) });
  } catch { throw new ApiError("The server cannot be reached. Check your connection and try again.", 0); }
  const t = await r.text();
  let d: any = null;
  try { d = t ? JSON.parse(t) : null; } catch { /* not JSON */ }
  if (!r.ok) {
    if (r.status === 401 && !path.startsWith("/auth")) window.dispatchEvent(new Event("signed-out"));
    const m = Array.isArray(d?.detail) ? d.detail.map((x: any) => `${x.loc?.slice(-1)[0] ?? ""}: ${x.msg}`).join(". ") : d?.detail;
    throw new ApiError(m || `The server returned an error (${r.status}).`, r.status);
  }
  return d as T;
}

export type Job = { id: string; kind: string; status: string; progress: number; message: string; error?: string; result?: any; author?: string };
export async function pollJob(wid: string, id: string, on: (j: Job) => void): Promise<Job> {
  let misses = 0;
  for (let n = 0; ; n++) {
    try {
      const j = await api<Job>(`/workflows/${wid}/jobs/${id}`);
      misses = 0; on(j);
      if (j.status === "done" || j.status === "failed") return j;
    } catch (e) { if (++misses > 5) throw e; }
    await new Promise((r) => setTimeout(r, n < 10 ? 400 : 1200));
  }
}

const UP: Record<string, string> = { tv: "TV", olv: "OLV", rte: "RTE", hcp: "HCP", hcps: "HCPs", dma: "DMA", dtc: "DTC", trx: "TRx", nbrx: "NBRx", crx: "CRx", nrx: "NRx", grps: "GRPs", npi: "NPI", ols: "OLS", roi: "ROI", id: "ID", ehr: "EHR", sms: "SMS", kbqs: "Business questions" };
export const nice = (s: any) => String(s ?? "").split(" x ").map((p) => p.split("_").filter(Boolean).map((w, i) => UP[w.toLowerCase()] ?? (i === 0 ? w.charAt(0).toUpperCase() + w.slice(1) : w)).join(" ")).join(" with ");
export const num = (v: any, d = 0) => (v === null || v === undefined || Number.isNaN(v) ? "–" : Number(v).toLocaleString("en-US", { maximumFractionDigits: d, minimumFractionDigits: d }));
export const big = (v: any) => {
  if (v === null || v === undefined) return "–";
  const a = Math.abs(v);
  return a >= 1e9 ? num(v / 1e9, 2) + "B" : a >= 1e6 ? num(v / 1e6, a >= 1e7 ? 1 : 2) + "M" : a >= 1e4 ? num(v / 1e3, a >= 1e5 ? 0 : 1) + "K" : num(v, a < 10 && a % 1 ? 2 : 0);
};
export const pct = (v: any, d = 1) => (v === null || v === undefined ? "–" : num(v, d) + "%");
export const month = (s: string) => new Date(s + "T00:00:00").toLocaleDateString("en-US", { month: "short", year: "2-digit" });
export const when = (s: string) => new Date(s).toLocaleString(undefined, { day: "numeric", month: "short", hour: "numeric", minute: "2-digit" });
export const clone = <T,>(x: T): T => JSON.parse(JSON.stringify(x));
export const same = (a: any, b: any) => JSON.stringify(a) === JSON.stringify(b);
export const describe = (t: any) => `decay ${t.alpha} over ${t.window}${t.delay ? `, delay ${t.delay}` : ""}, ${t.saturation === "none" ? "linear" : t.saturation + " " + Object.entries(t.params).map(([k, v]) => `${k}=${v}`).join(" ")}`;
export const LEVEL: Record<string, string> = { hcp: "HCP", dma: "Market" };
