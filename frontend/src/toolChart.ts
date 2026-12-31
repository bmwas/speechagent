// The tool chart's data: what the agent sends, how the page keeps it, and how it is written out.

export type During = "talking" | "listening" | "silence" | "";

/** One step of a chain: what had come in, what it thought and did, what followed. In order of time. */
export type Step = {
  what:
    | "own" | "you" | "result" | "later" | "finding" | "guidance" // what had come in
    | "thought" | "called" | "call" | "returned" | "in" | "said" | "quiet" | "led";
  t: number;
  t1?: number;
  n?: number;
  name?: string;
  text?: string;
  args?: Record<string, unknown> | string;
  status?: string;
  earlier?: boolean; // it had acted on this before
};

export type Row = {
  n: number;
  rev: number;
  kind: "call" | "thought" | "finding" | "guidance" | "announced" | "unsaid" | "told" | "scene" | "memory";
  t: number;
  during: During;
  text?: string;
  name?: string;
  // calls
  status?: string;
  args?: Record<string, unknown> | string;
  port?: Record<string, unknown>;
  t_call?: number;
  t_done?: number;
  write_ms?: number;
  run_ms?: number;
  result?: string;
  silent?: boolean;
  raw?: string;
  later?: string;
  t_later?: number;
  t_in?: number;
  t_heard?: number;
  quiet?: number;
  unit?: number;
  unit_in?: number;
  chain?: Step[];
};

export type Span = { n: number; rev: number; who: "you" | "it"; t: number; t1: number; text: string; cut?: boolean; chain?: Step[] };

export type Tool = { name: string; about: string };

export type Reply = {
  ok: boolean;
  visit: string;
  rev: number;
  started_at: number;
  now: number;
  ended: boolean;
  captions: boolean;
  total: number;
  counts: Record<string, number>;
  rows: Row[];
  spans: Span[];
  menu?: Tool[];
};

export type Chart = Omit<Reply, "ok" | "menu"> & { menu: Tool[] };

const byAge = <T extends { n: number }>(old: T[], changed: T[]): T[] => {
  if (!changed.length) return old;
  const all = new Map(old.map((x) => [x.n, x]));
  for (const x of changed) all.set(x.n, x);
  return [...all.values()].sort((a, b) => a.n - b.n);
};

/** Put what has changed over what the page has. Another visit starts afresh. */
export function merge(old: Chart | null, got: Reply): Chart {
  const same = old && old.visit === got.visit ? old : null;
  return {
    ...got,
    rows: byAge(same?.rows ?? [], got.rows),
    spans: byAge(same?.spans ?? [], got.spans),
    menu: got.menu ?? same?.menu ?? [],
  };
}

export const LABELS: Record<string, string> = {
  note: "Chart note",
  ask_item: "Ask item",
  request_specialist: "Ask specialist",
  check_visibility: "Frame check",
  look_closer: "Look closer",
  recall_visit_moments: "Recall",
  get_time: "Clock",
  show_message: "On screen",
  clear_message: "Clear screen",
  escalate_safety_alert: "Safety alert",
};
export const label = (name?: string) => (name ? LABELS[name] || name.replace(/_/g, " ") : "Call");

export const DURING: Record<string, string> = {
  talking: "While it talked",
  listening: "While you talked",
  silence: "In silence",
};

export type Tone = "busy" | "good" | "plain" | "warn" | "bad";
const STATUS: Record<string, [Tone, string]> = {
  writing: ["busy", "Being written"],
  running: ["busy", "Running"],
  ok: ["good", "OK"],
  nothing_found: ["plain", "Nothing found"],
  not_assessable: ["plain", "Not assessable"],
  already_running: ["plain", "Already running"],
  unavailable: ["warn", "Unavailable"],
  late: ["warn", "Too slow"],
  refused: ["bad", "Refused"],
  failed: ["bad", "Failed"],
  malformed: ["bad", "Not a valid call"],
  "not delivered": ["bad", "Not delivered"],
  "cut off": ["bad", "Cut off"],
};
export function status(row: Row): { tone: Tone; text: string; mark: string } {
  const s = row.status || "";
  const [tone, text] = STATUS[s] ?? ["good", s ? s[0].toUpperCase() + s.slice(1).replace(/_/g, " ") : "Done"];
  return { tone, text, mark: { busy: "…", good: "✓", plain: "–", warn: "!", bad: "✕" }[tone] };
}

export const isOpen = (row: Row) => row.kind === "call" && row.t_done == null;
export const stamp = (t: number) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;
export const secs = (s: number) => `${s < 10 ? s.toFixed(1) : Math.round(s)} s`;
export const took = (ms: number) => (ms < 1000 ? `${ms} ms` : secs(ms / 1000));

/** Seconds of this voice between two moments. */
export const voiced = (spans: Span[], who: Span["who"], from: number, to: number) =>
  spans.reduce((sum, s) => (s.who === who ? sum + Math.max(0, Math.min(s.t1, to) - Math.max(s.t, from)) : sum), 0);

export const pretty = (value: unknown): string => {
  if (value == null || (typeof value === "object" && !Object.keys(value).length)) return "no arguments";
  return typeof value === "string" ? value : JSON.stringify(value, null, 2);
};

/** How long the call took to write and to run, and who was heard in the meantime. */
export function timing(row: Row, chart: Chart): string {
  const end = row.t_done ?? chart.now;
  const parts: string[] = [];
  if (row.t_call != null) parts.push(row.t_call - row.t < 0.05 ? "Written at once" : `Written in ${secs(row.t_call - row.t)}`);
  if (row.run_ms != null) parts.push(`ran ${took(row.run_ms)}`);
  const it = voiced(chart.spans, "it", row.t, end);
  const you = voiced(chart.spans, "you", row.t, end);
  if (it >= 0.1) parts.push(`it spoke for ${secs(it)} meanwhile`);
  if (you >= 0.1) parts.push(`you spoke for ${secs(you)} meanwhile`);
  const text = parts.join(", ");
  return text && text[0].toUpperCase() + text.slice(1);
}

export type Lane = "you" | "it" | "quiet" | "tool" | "out";

/** Guidance with a name of its own. */
const SENT: Record<string, string> = { opening: "Opening instruction", recap: "Summary of the visit so far" };

/** A step in words. The patient's voice comes from its own stretch, which may still be growing. */
export function phrase(step: Step, chart: Chart): { lane: Lane; title: string; text: string } {
  const tool = label(step.name);
  const text = step.text ?? "";
  switch (step.what) {
    case "you": {
      const span = chart.spans.find((s) => s.n === step.n);
      const said = span?.text || text;
      const long = (span?.t1 ?? step.t1 ?? step.t) - step.t;
      if (step.earlier) return { lane: "you", title: said ? "Earlier, you said" : `Earlier, you spoke for ${secs(long)}`, text: said };
      return { lane: "you", title: said ? "You said" : `You spoke for ${secs(long)}`, text: said };
    }
    case "own":
      return { lane: "out", title: "Nothing new had come in", text: "It acted on its own, or on what it saw." };
    case "result":
      return { lane: "tool", title: `${tool} had returned`, text };
    case "later":
      return { lane: "tool", title: `The late answer of ${tool} came in`, text };
    case "finding":
      return { lane: "out", title: `A finding came in${step.name ? ` from ${step.name}` : ""}`, text };
    case "guidance":
      return { lane: "out", title: SENT[step.name ?? ""] ?? "Guidance came in", text };
    case "thought":
      return { lane: "quiet", title: "It thought", text };
    case "called":
      return { lane: "quiet", title: `It had just called ${tool}`, text: "" };
    case "call":
      return { lane: "quiet", title: step.name ? `It called ${tool}` : "It began a call", text: text && `while saying: ${text}` };
    case "returned":
      return { lane: "tool", title: status({ status: step.status } as Row).text, text };
    case "in":
      return { lane: "quiet", title: "The model got the result", text: "" };
    case "said":
      return { lane: "it", title: "Then it said", text };
    case "quiet":
      return { lane: "it", title: "It said nothing in the 20 s after", text: "" };
    case "led":
      return { lane: "quiet", title: step.name ? `Then it called ${tool}` : "Then it thought", text };
  }
}

/** What an open call is waiting for, as the last line of its chain. */
export function waiting(row: Row, chart: Chart): string {
  if (chart.ended || row.kind !== "call") return "";
  if (row.status === "writing") return "Writing the call";
  if (row.t_done == null) return "The tool is working";
  if (row.status === "malformed" || row.t_heard != null || row.quiet != null) return "";
  return row.t_in == null && chart.now - row.t_done < 3 ? "The result goes in with the next second" : "Nothing said since";
}

/** What came before a thought or its words, in short. */
export function after(chain: Step[] | undefined): string {
  const names = (chain ?? []).filter((s) => !s.earlier).map(
    (s) =>
      ({
        you: "you spoke",
        result: `${label(s.name)} returned`,
        later: `late answer of ${label(s.name)}`,
        finding: "a finding",
        guidance: SENT[s.name ?? ""]?.toLowerCase().replace(/^/, "the ") ?? "guidance",
        thought: "its thought",
        called: `calling ${label(s.name)}`,
      })[s.what as string] ?? "",
  );
  return [...new Set(names.filter(Boolean))].join(", ");
}

function rowText(row: Row, chart: Chart): string {
  const at = `${new Date((chart.started_at + row.t) * 1000).toLocaleTimeString()} (${stamp(row.t)})`;
  if (row.kind !== "call") {
    const why = after(row.chain);
    return `### ${at}  ${row.kind}${row.name ? ` (${row.name})` : ""}\n\n${row.text ?? ""}${why ? `\n\nAfter: ${why}` : ""}`;
  }
  let last = 0;
  const steps = (row.chain ?? []).map((s, i) => {
    const p = phrase(s, chart);
    const gap = i ? ` (+${secs(Math.max(0, s.t - last))})` : "";
    last = s.t;
    const args = s.what === "call" ? ` \`${JSON.stringify(s.args ?? {})}\`` : "";
    return `${i + 1}. ${stamp(s.t)}${gap} ${p.title}${args}${p.text ? `: ${p.text}` : ""}`;
  });
  return [
    `### ${at}  ${label(row.name)} (\`${row.name || "?"}\`): ${status(row).text}`,
    "",
    ...steps,
    "",
    ...(row.during ? [`- ${DURING[row.during]}`] : []),
    ...(timing(row, chart) ? [`- ${timing(row, chart)}`] : []),
    ...(row.silent ? ["- The result was for the model only"] : []),
    ...(row.port ? [`- In msestream: \`${JSON.stringify(row.port)}\``] : []),
  ].join("\n");
}

export function asMarkdown(chart: Chart): string {
  const counts = Object.entries(chart.counts).sort((a, b) => b[1] - a[1]);
  const speech = chart.spans.map(
    (s) =>
      `- ${stamp(s.t)} to ${stamp(s.t1)} ${s.who === "you" ? "You" : "It"}${s.cut ? " (cut off)" : ""}: ${s.text || "(no words)"}` +
      (s.who === "it" && after(s.chain) ? ` (after: ${after(s.chain)})` : ""),
  );
  return [
    `# Tool chart, ${new Date(chart.started_at * 1000).toLocaleString()}`,
    `Visit \`${chart.visit}\`. ${chart.total} calls in ${stamp(chart.now)}${chart.ended ? "" : " so far"}.`,
    counts.map(([name, n]) => `- \`${name}\`: ${n}`).join("\n"),
    "## Calls and thoughts",
    ...chart.rows.map((row) => rowText(row, chart)),
    "## What was said",
    speech.join("\n") || "Nothing.",
    "",
  ].join("\n\n");
}
