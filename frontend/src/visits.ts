import { label } from "./toolChart";
import data from "./visits.json";

export type Beat = { kind: "listen" | "say" | "do" | "wait" | "cue"; text: string; seconds?: number };
export type Scene = {
  id: string;
  set: string;
  what: string;
  beats: Beat[];
  others: string[];
  planned: string[];
  hear: string;
  fail: string;
  orders: boolean;
};
export type Visit = {
  id: string;
  title: string;
  question: string;
  why: string;
  minutes: number;
  props: string[];
  staff: boolean;
  ifNot: string;
  scenes: Scene[];
};
export type Reason = { id: string; label: string; why: string; visits: string[] };

export type Check = { state: "ok" | "wait" | "bad" | "skip"; text: string; row?: number; tool?: string };
/** What the server knows of the visit being played: GET /api/script. */
export type Run = {
  ok: boolean;
  script: string;
  visit: string;
  scene: string;
  row: number;
  checks: Check[];
  said: string;
  screen: string;
  verdict: "pass" | "fail" | "open";
};

export type Mark = "pass" | "fail" | "skip";
export type Result = { mark: Mark; at: number; chart: string; visit: string; row: number; note: string; why: string };
export type Results = Record<string, Result>;

export const VISITS = data.visits as Visit[];
export const REASONS = data.reasons as Reason[];
export const findVisit = (id: string | null) => VISITS.find((v) => v.id === id) ?? null;

const RESULTS = "sa-visit-results";
const REASON = "sa-visit-reason";

function read<T>(key: string, other: T): T {
  try {
    return (JSON.parse(localStorage.getItem(key) ?? "null") as T) ?? other;
  } catch {
    return other;
  }
}
function write(key: string, value: unknown) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    /* a full or closed store: the page goes on without */
  }
}
export const loadResults = () => read<Results>(RESULTS, {});
export const loadReason = () => read<string>(REASON, "");
export const storeReason = (id: string) => write(REASON, id);
export const clearResults = () => write(RESULTS, {});
export function storeResult(scene: string, result: Result): Results {
  const next = { ...loadResults(), [scene]: result };
  write(RESULTS, next);
  return next;
}

/** The visits of the chosen reason, in order; all of them when none is chosen. */
export function route(reason: string): Visit[] {
  const ids = REASONS.find((r) => r.id === reason)?.visits;
  return ids ? ids.map((id) => VISITS.find((v) => v.id === id)!) : VISITS;
}

/** A check in words, with the tool under the name that the chart uses. */
export const checkText = (c: Check) => [c.tool && label(c.tool), c.text].filter(Boolean).join(": ");

export const MARK: Record<Mark, string> = { pass: "passed", fail: "failed", skip: "skipped" };

const cell = (s: string) => s.replace(/\|/g, "/").replace(/\s+/g, " ").trim();

export function asMarkdown(results: Results, visits = VISITS): string {
  const out: string[] = ["# Test visits", ""];
  for (const v of visits) {
    if (!v.scenes.some((s) => results[s.id])) continue;
    out.push(`## ${v.title}`, "", "| Scene | Result | Chart | When | Visit, row | Notes |", "| --- | --- | --- | --- | --- | --- |");
    for (const s of v.scenes) {
      const r = results[s.id];
      if (!r) out.push(`| ${cell(s.what)} (${s.id}) | not played | | | | |`);
      else
        out.push(
          `| ${cell(s.what)} (${s.id}) | ${MARK[r.mark]} | ${r.chart || "not checked"} | ${new Date(r.at).toLocaleString()} | ${r.visit ? `${r.visit}, ${r.row}` : ""} | ${cell([r.note, r.why].filter(Boolean).join(". "))} |`,
        );
    }
    out.push("");
  }
  return out.join("\n");
}
