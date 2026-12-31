import { useEffect, useLayoutEffect, useMemo, useRef, useState, type RefObject } from "react";
import {
  DURING,
  after,
  asMarkdown,
  isOpen,
  label,
  merge,
  phrase,
  pretty,
  secs,
  stamp,
  status,
  timing,
  waiting,
  type Chart,
  type Reply,
  type Row,
  type Span,
} from "./toolChart";

const POLL_MS = 400;
const PAGE = 60; // cards drawn at once
const ZOOM = [4, 8, 16, 32]; // pixels a second
const LANES = 5;
const NONE: Row[] = [];

/** The tool chart of the running visit, or of the last one. Null where the model has no tools. */
function useToolChart(connected: boolean, room: string): Chart | null {
  const [chart, setChart] = useState<Chart | null>(null);
  const have = useRef<Chart | null>(null);
  useEffect(() => {
    let stop = false;
    let timer = 0;
    const poll = async () => {
      const { visit = "", rev = 0 } = have.current ?? {};
      let wait = 1500;
      try {
        const q = new URLSearchParams({ room, visit, after: String(rev) });
        const r = await fetch(`/api/tools/chart?${q}`, { signal: AbortSignal.timeout(4000) });
        const got = (await r.json()) as Reply;
        if (stop) return;
        // A lost request changes nothing: the next one brings what this one would have.
        if (got.ok) have.current = merge(have.current, got);
        else if (connected) have.current = null;
        setChart(have.current);
        if (got.ok) wait = POLL_MS;
      } catch {
        /* asked again below */
      }
      // After the visit, go on until its last rows are in.
      const live = connected || (have.current != null && !have.current.ended);
      if (!stop && live) timer = window.setTimeout(poll, wait);
    };
    void poll();
    return () => {
      stop = true;
      window.clearTimeout(timer);
    };
  }, [connected, room]);
  return chart;
}

/** What the camera showed when each call began. Small pictures that stay in this tab: never sent, never saved. */
function useCamera(camera: RefObject<HTMLVideoElement | null>, chart: Chart | null, on: boolean) {
  const last = useRef<{ at: number; url: string }[]>([]);
  const kept = useRef(new Map<number, string>());
  useEffect(() => {
    if (!on) return;
    const canvas = document.createElement("canvas");
    const id = setInterval(() => {
      const v = camera.current;
      if (!v?.videoWidth) return;
      canvas.width = 192;
      canvas.height = Math.round((192 * v.videoHeight) / v.videoWidth);
      canvas.getContext("2d")?.drawImage(v, 0, 0, canvas.width, canvas.height);
      last.current = [...last.current.slice(-14), { at: performance.now(), url: canvas.toDataURL("image/jpeg", 0.7) }];
    }, 700);
    return () => clearInterval(id);
  }, [camera, on]);
  const visit = chart?.visit;
  useEffect(() => kept.current.clear(), [visit]);
  const read = useRef(0);
  if (chart && chart.rev !== read.current) {
    read.current = chart.rev;
    for (const row of chart.rows.slice(-12)) {
      const ago = chart.now - row.t;
      if (row.kind !== "call" || kept.current.has(row.n) || ago > 9) continue;
      const at = performance.now() - ago * 1000;
      const best = last.current.reduce<{ at: number; url: string } | null>(
        (a, b) => (a && Math.abs(a.at - at) <= Math.abs(b.at - at) ? a : b),
        null,
      );
      if (best && Math.abs(best.at - at) < 1500) kept.current.set(row.n, best.url);
      if (kept.current.size > 200) kept.current.delete(kept.current.keys().next().value!);
    }
  }
  return kept.current;
}

function save(name: string, type: string, text: string) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/** ``focus``: a row that something else on the page points at. */
type Props = { connected: boolean; room: string; camera: RefObject<HTMLVideoElement | null>; focus?: { n: number } | null };

export default function ToolChart({ connected, room, camera, focus }: Props) {
  const chart = useToolChart(connected, room);
  const pictures = useCamera(camera, chart, connected);
  const [tab, setTab] = useState<"chart" | "tools">("chart");
  const [tool, setTool] = useState("");
  const [onlyCalls, setOnlyCalls] = useState(false);
  const [picked, setPicked] = useState(0);
  const [shown, setShown] = useState(PAGE);
  const [copied, setCopied] = useState("");
  const list = useRef<HTMLDivElement>(null);

  const visit = chart?.visit;
  useEffect(() => {
    setPicked(0);
    setShown(PAGE);
    setTool("");
  }, [visit]);

  useEffect(() => {
    if (!focus) return;
    setTab("chart");
    setOnlyCalls(false);
    setShown(10_000);
    setPicked(focus.n);
    list.current?.closest("section")?.scrollIntoView({ behavior: "smooth", block: "start" });
  }, [focus]);

  // Moves the list only, so the time line stays in sight.
  useEffect(() => {
    const box = list.current;
    const card = tab === "chart" && picked ? box?.querySelector(`[data-n="${picked}"]`) : null;
    if (box) box.scrollTop = card ? box.scrollTop + card.getBoundingClientRect().top - box.getBoundingClientRect().top - 4 : 0;
  }, [picked, tab, tool]);

  if (!chart) return null;

  const running = chart.rows.filter(isOpen).length;
  const file = `tool-chart-${new Date(chart.started_at * 1000).toISOString().slice(0, 19).replace(/[:T]/g, "-")}`;
  const log: (Row | Span)[] =
    tab === "tools"
      ? chart.rows.filter((r) => r.kind === "call" && r.name === tool)
      : onlyCalls
        ? chart.rows.filter((r) => r.kind === "call")
        : [...chart.rows, ...chart.spans].sort((a, b) => a.t - b.t || a.n - b.n);
  const cards = log.reverse();

  const pick = (n: number) => {
    if (n === picked && tab === "chart") return setPicked(0);
    const row = chart.rows.find((r) => r.n === n);
    if (row?.kind !== "call") setOnlyCalls(false);
    setTab("chart");
    const later = [...chart.rows, ...chart.spans].filter((x) => x.t >= (row ?? chart.spans.find((s) => s.n === n))!.t).length;
    if (later > shown) setShown(later + 10);
    setPicked(n);
  };
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(asMarkdown(chart));
      setCopied("Copied");
    } catch {
      setCopied("Could not copy");
    }
    setTimeout(() => setCopied(""), 1800);
  };

  return (
    <section className="tool-desk" aria-label="Tool chart">
      <header className="desk-head">
        <h2>Tool chart</h2>
        <span className={`desk-live${chart.ended ? "" : " on"}`}>{chart.ended ? "Visit ended" : "Live"}</span>
        <span className="desk-sum">
          {chart.total} {chart.total === 1 ? "call" : "calls"}
          {running ? `, ${running} open now` : ""}
        </span>
        <span className="desk-actions">
          <button type="button" className="secondary" onClick={() => void copy()}>
            {copied || "Copy"}
          </button>
          <button type="button" className="secondary" onClick={() => save(`${file}.md`, "text/markdown", asMarkdown(chart))}>
            Download
          </button>
          <button
            type="button"
            className="secondary"
            onClick={() => save(`${file}.json`, "application/json", JSON.stringify(chart, null, 1))}
          >
            JSON
          </button>
        </span>
      </header>

      <Timeline key={chart.visit} chart={chart} picked={picked} onPick={pick} />

      <div className="desk-tabs">
        <button type="button" className={tab === "chart" ? "on" : ""} aria-pressed={tab === "chart"} onClick={() => setTab("chart")}>
          Chart
        </button>
        <button
          type="button"
          className={tab === "tools" ? "on" : ""}
          aria-pressed={tab === "tools"}
          onClick={() => {
            setTab("tools");
            setTool("");
          }}
        >
          Tools
        </button>
        {tab === "chart" && (
          <label className="desk-only">
            <input type="checkbox" checked={onlyCalls} onChange={(e) => setOnlyCalls(e.target.checked)} /> Calls only
          </label>
        )}
      </div>

      <div className="desk-body" ref={list}>
        {tab === "tools" && !tool ? (
          <Tools chart={chart} onOpen={setTool} />
        ) : (
          <>
            {tab === "tools" && (
              <div className="desk-tool">
                <b>{label(tool)}</b> <code>{tool}</code> {chart.menu.find((m) => m.name === tool)?.about}
              </div>
            )}
            {cards.length === 0 && (
              <p className="desk-empty">
                {tab === "tools"
                  ? "Not called in this visit."
                  : "Nothing yet. Tell it how you slept, or hold something up."}
              </p>
            )}
            {cards
              .slice(0, shown)
              .map((x) =>
                !("who" in x) && x.kind === "call" ? (
                  <CallCard key={x.n} row={x} chart={chart} picked={x.n === picked} picture={pictures.get(x.n)} onPick={pick} />
                ) : (
                  <Line key={x.n} x={x} picked={x.n === picked} />
                ),
              )}
            {cards.length > shown && (
              <button type="button" className="secondary" onClick={() => setShown(shown + PAGE)}>
                Show {Math.min(PAGE, cards.length - shown)} older
              </button>
            )}
          </>
        )}
      </div>
    </section>
  );
}

const KIND: Record<Exclude<Row["kind"], "call">, string> = {
  thought: "Thought",
  finding: "Finding sent in",
  guidance: "Guidance sent in",
  announced: "Announced its silent work",
  unsaid: "Kept to itself (you did not hear this)",
  told: "Told you what it saw",
  scene: "Scene",
  memory: "It forgot",
};

/** A thought, something sent in, or a voice: one line, with what came before it. */
function Line({ x, picked }: { x: Row | Span; picked: boolean }) {
  const voice = "who" in x;
  const kind = voice ? x.who : x.kind;
  const title = voice ? (x.who === "you" ? "You" : "It") : KIND[x.kind as keyof typeof KIND];
  const text = x.text || (voice ? `spoke for ${secs(x.t1 - x.t)}` : "");
  const why = kind === "it" || kind === "thought" ? after(x.chain) : "";
  return (
    <article data-n={x.n} className={`slip-line ${kind}${picked ? " picked" : ""}`}>
      <span className="slip-when">{stamp(x.t)}</span>
      <b>{title}</b>
      <span>
        {!voice && x.name && x.name !== "opening" && x.kind !== "scene" ? `${x.name === "recap" ? "Summary" : label(x.name)}: ` : ""}
        {text}
        {voice && x.cut ? " (cut off by you)" : ""}
        {why && <small>After: {why}</small>}
      </span>
    </article>
  );
}

type CardProps = { row: Row; chart: Chart; picked: boolean; picture?: string; onPick: (n: number) => void };

function CallCard({ row, chart, picked, picture, onPick }: CardProps) {
  const s = status(row);
  const chain = row.chain ?? [];
  const wait = waiting(row, chart);
  return (
    <article data-n={row.n} className={`slip ${row.during || "none"}${isOpen(row) ? " open" : ""}${picked ? " picked" : ""}`}>
      <div className="slip-lane">
        <span>{DURING[row.during] ?? "Call"}</span>
        <span className="slip-when">
          {new Date((chart.started_at + row.t) * 1000).toLocaleTimeString()} ({stamp(row.t)})
        </span>
      </div>
      <div className="slip-head">
        <b>{row.name ? label(row.name) : row.status === "writing" ? "Writing a call" : "Unreadable call"}</b>
        {row.name && <code>{row.name}</code>}
        <span className={`slip-status tone-${s.tone}`}>
          <i aria-hidden="true">{s.mark}</i> {s.text}
        </span>
      </div>
      <div className="slip-story">
        <ol>
          {chain.map((step, i) => {
            const p = phrase(step, chart);
            const gap = i ? step.t - chain[i - 1].t : 0;
            const go = step.n && step.n !== row.n;
            return (
              <li key={i} className={`${p.lane}${step.what === "call" ? " this" : ""}${step.what === "returned" ? ` tone-${s.tone}` : ""}`}>
                <span className="slip-when">
                  {stamp(step.t)}
                  {gap >= 0.05 && <small>+{secs(gap)}</small>}
                </span>
                <div>
                  {go ? (
                    <button type="button" className="story-link" onClick={() => onPick(step.n!)}>
                      {p.title}
                    </button>
                  ) : (
                    <b>{p.title}</b>
                  )}
                  {step.what === "returned" && row.silent && <small className="slip-note">for the model only</small>}
                  {step.what === "call" && (row.status !== "writing" || pretty(row.args) !== "no arguments") && <pre>{pretty(row.args)}</pre>}
                  {p.text && <p>{p.text}</p>}
                </div>
              </li>
            );
          })}
          {wait && (
            <li className="wait">
              <span className="slip-when">{stamp(chart.now)}</span>
              <div>{wait}</div>
            </li>
          )}
        </ol>
        {picture && (
          <figure>
            <img src={picture} alt="What the camera showed when the call began" />
            <figcaption>Camera then</figcaption>
          </figure>
        )}
      </div>
      <p className="slip-time">{timing(row, chart)}</p>
      {(row.port || row.raw) && (
        <details>
          <summary>Exact text</summary>
          {row.raw && <pre>{`${row.status === "malformed" ? "What the model wrote" : "What the model was given"}:\n${row.raw}`}</pre>}
          {row.port && <pre>{`The same call in msestream:\n${pretty(row.port)}`}</pre>}
          <pre>{`In the logs: visit ${chart.visit}, row ${row.n}, begun in second ${row.unit ?? "?"}${row.unit_in != null ? `, result in second ${row.unit_in}` : ""}`}</pre>
        </details>
      )}
    </article>
  );
}

function Tools({ chart, onOpen }: { chart: Chart; onOpen: (name: string) => void }) {
  const known = new Set(chart.menu.map((m) => m.name));
  const all = [
    ...chart.menu,
    ...Object.keys(chart.counts)
      .filter((name) => !known.has(name))
      .map((name) => ({ name, about: "Not on the menu. The model made this name up." })),
  ];
  const n = (name: string) => chart.counts[name] ?? 0;
  return (
    <>
      {[...all]
        .sort((a, b) => n(b.name) - n(a.name))
        .map((m) => (
          <button type="button" key={m.name} className="tool-card" onClick={() => onOpen(m.name)}>
            <span>
              <b>{label(m.name)}</b> <code>{m.name}</code>
              <small>{m.about}</small>
            </span>
            <strong>{n(m.name)}</strong>
          </button>
        ))}
    </>
  );
}

type Bar = { row: Row; lane: number; end: number };

/** Calls that overlap get a line each. A name needs room too, so the next bar starts behind it. */
function pack(rows: Row[], now: number, px: number): { bars: Bar[]; lanes: number } {
  const free: number[] = [];
  const bars = rows.map((row) => {
    const end = row.t_done ?? Math.max(now, row.t);
    const until = Math.max(end * px, row.t * px + 4) + label(row.name).length * 6.6 + 14;
    let lane = free.findIndex((x) => x <= row.t * px);
    if (lane < 0) lane = free.length < LANES ? free.length : free.indexOf(Math.min(...free));
    free[lane] = Math.max(until, free[lane] ?? 0);
    return { row, lane, end };
  });
  return { bars, lanes: Math.max(2, free.length) };
}

function Timeline({ chart, picked, onPick }: { chart: Chart; picked: number; onPick: (n: number) => void }) {
  const box = useRef<HTMLDivElement>(null);
  const [zoom, setZoom] = useState(2);
  const [follow, setFollow] = useState(true);
  const [view, setView] = useState({ left: 0, width: 800 });
  const [over, setOver] = useState<Row | Span | null>(null);
  const px = ZOOM[zoom];
  const { rows, spans, now } = chart;

  const { bars, lanes } = useMemo(() => {
    const calls = rows.filter((r) => r.kind === "call");
    return pack(calls.length ? calls : NONE, now, px);
  }, [rows, now, px]);
  const width = Math.max(now * px + 90, view.width);

  useLayoutEffect(() => {
    const el = box.current;
    if (el && follow) el.scrollLeft = el.scrollWidth;
  }, [follow, width]);
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const see = () => setView({ left: el.scrollLeft, width: el.clientWidth });
    see();
    const eye = new ResizeObserver(see);
    eye.observe(el);
    return () => eye.disconnect();
  }, []);

  // Only what is in sight is drawn, so an hour costs no more than a minute.
  const from = (view.left - 200) / px;
  const to = (view.left + view.width + 200) / px;
  const seen = (a: number, b: number) => b >= from && a <= to;
  const step = [1, 2, 5, 10, 15, 30, 60].find((s) => s * px >= 64) ?? 60;
  const ticks: number[] = [];
  for (let t = Math.max(0, Math.floor(from / step) * step); t <= Math.min(to, width / px); t += step) ticks.push(t);

  const place = (a: number, b: number, least = 3) => ({ left: a * px, width: Math.max(least, (b - a) * px) });
  const marks = rows.filter((r) => r.kind !== "call" && r.kind !== "scene" && seen(r.t, r.t_done ?? r.t));
  const scenes = rows.filter((r) => r.kind === "scene" && seen(r.t, r.t + 200 / px));
  const pickedOne = rows.find((r) => r.n === picked) ?? spans.find((s) => s.n === picked);
  const told = over ?? pickedOne;

  // The chain of the call that was picked, or of the newest one, is drawn as arrows.
  const story = pickedOne && !("who" in pickedOne) && pickedOne.kind === "call" ? pickedOne : picked ? undefined : bars.at(-1)?.row;
  const { edges, linked } = useMemo(() => links(story, chart, bars, px), [story, chart, bars, px]);
  const dim = (n: number) => (picked && linked.size > 1 && !linked.has(n) ? " dim" : "");

  const change = (next: number) => {
    const el = box.current;
    const mid = el ? (el.scrollLeft + el.clientWidth / 2) / px : 0;
    setZoom(next);
    if (el && !follow) requestAnimationFrame(() => (el.scrollLeft = mid * ZOOM[next] - el.clientWidth / 2));
  };
  const watch = (x: Row | Span) => ({
    onMouseEnter: () => setOver(x),
    onMouseLeave: () => setOver(null),
    onFocus: () => setOver(x),
    onBlur: () => setOver(null),
  });

  return (
    <div className="time">
      <div className="time-grid">
        <div className="time-names" aria-hidden="true">
          <span className="axis" />
          <span>You</span>
          <span>It speaks</span>
          <span>Thinks</span>
          <span style={{ height: lanes * 24 }}>Calls</span>
        </div>
        <div
          className="time-box"
          ref={box}
          tabIndex={0}
          aria-label="Time line"
          onScroll={(e) => {
            const el = e.currentTarget;
            setView({ left: el.scrollLeft, width: el.clientWidth });
            setFollow(el.scrollWidth - el.clientWidth - el.scrollLeft < 48);
          }}
        >
          <div className="time-track" style={{ width }}>
            {ticks.map((t) => (
              <span key={t} className="tick" style={{ left: t * px }}>
                {stamp(t)}
              </span>
            ))}
            {scenes.map((r) => (
              <span key={r.n} className="time-scene" style={{ left: r.t * px }}>
                <b>{r.text?.split(".")[0]}</b>
              </span>
            ))}
            {!chart.ended && <span className="time-now" style={{ left: now * px }} />}
            {(["you", "it"] as const).map((who) => (
              <div key={who} className="time-row">
                {spans
                  .filter((s) => s.who === who && seen(s.t, s.t1))
                  .map((s) => (
                    <span key={s.n} className={`voice ${who}${s.cut ? " cut" : ""}${dim(s.n)}`} style={place(s.t, s.t1)} {...watch(s)} />
                  ))}
              </div>
            ))}
            <div className="time-row">
              {marks.map((r) => (
                <button
                  type="button"
                  key={r.n}
                  className={`mark ${r.kind}${r.n === picked ? " picked" : ""}${dim(r.n)}`}
                  style={place(r.t, r.kind === "thought" ? (r.t_done ?? now) : r.t, 8)}
                  aria-label={`${KIND[r.kind as keyof typeof KIND]} at ${stamp(r.t)}`}
                  onClick={() => onPick(r.n)}
                  {...watch(r)}
                />
              ))}
            </div>
            <div className="time-row calls" style={{ height: lanes * 24 }}>
              {bars
                .filter((b) => seen(b.row.t, b.end + 160 / px))
                .map(({ row, lane, end }) => {
                  const s = status(row);
                  const called = row.t_call ?? end;
                  return (
                    <button
                      type="button"
                      key={row.n}
                      className={`call tone-${s.tone}${row.n === picked ? " picked" : ""}${dim(row.n)}`}
                      style={{ left: row.t * px, top: lane * 24 }}
                      aria-label={`${label(row.name)} at ${stamp(row.t)}, ${s.text}`}
                      onClick={() => onPick(row.n)}
                      {...watch(row)}
                    >
                      <i className="write" style={{ width: Math.max(2, (called - row.t) * px) }} />
                      <i className="run" style={{ width: Math.max(4, (end - called) * px) }} />
                      <span>
                        {row.name ? label(row.name) : "…"} {s.tone === "busy" ? "" : s.mark}
                      </span>
                    </button>
                  );
                })}
            </div>
            <svg className="time-links" width={width} height={20 + 66 + lanes * 24} aria-hidden="true">
              <defs>
                <marker id="tool-tip" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto">
                  <path d="M0 0.5 8 4 0 7.5z" />
                </marker>
              </defs>
              {edges.map((d) => (
                <path key={d} d={d} markerEnd="url(#tool-tip)" />
              ))}
            </svg>
          </div>
        </div>
      </div>
      <div className="time-foot">
        <p className="time-told">{told ? tell(told, chart) : <Key kinds={new Set(rows.map((r) => r.kind))} />}</p>
        <span className="desk-actions">
          {!follow && (
            <button type="button" onClick={() => setFollow(true)}>
              {chart.ended ? "To the end" : "Back to live"}
            </button>
          )}
          <button type="button" className="secondary" aria-label="Show more time" disabled={!zoom} onClick={() => change(zoom - 1)}>
            −
          </button>
          <button type="button" className="secondary" aria-label="Show less time" disabled={zoom === ZOOM.length - 1} onClick={() => change(zoom + 1)}>
            +
          </button>
        </span>
      </div>
    </div>
  );
}

/** Arrows along a chain: what had come in, the thought, the call, and what followed the result. */
function links(row: Row | undefined, chart: Chart, bars: Bar[], px: number): { edges: string[]; linked: Set<number> } {
  const linked = new Set<number>();
  if (!row?.chain) return { edges: [], linked };
  type Spot = { a: number; b: number; y: number };
  const middle = { you: 31, it: 53, quiet: 75 };
  const spot = (n: number | undefined): Spot | null => {
    const span = chart.spans.find((s) => s.n === n);
    if (span) return { a: span.t, b: span.t1, y: middle[span.who === "you" ? "you" : "it"] };
    const bar = bars.find((b) => b.row.n === n);
    if (bar) return { a: bar.row.t, b: bar.row.t_in ?? bar.end, y: 86 + bar.lane * 24 + 11 };
    const mark = chart.rows.find((r) => r.n === n);
    return mark ? { a: mark.t, b: mark.t_done ?? mark.t, y: middle.quiet } : null;
  };
  const edges: string[] = [];
  const join = (from: Spot | null, to: Spot | null, at = to?.a ?? 0) => {
    if (!from || !to) return;
    const x2 = at * px;
    const x1 = Math.min(from.b * px, Math.max(from.a * px, x2 - 10));
    const bend = Math.max(12, (x2 - x1) / 2);
    edges.push(`M${x1.toFixed(1)} ${from.y}C${(x1 + bend).toFixed(1)} ${from.y} ${(x2 - bend).toFixed(1)} ${to.y} ${x2.toFixed(1)} ${to.y}`);
  };
  linked.add(row.n);
  const me = spot(row.n);
  const at = row.chain.findIndex((s) => s.what === "call");
  const before = row.chain.slice(0, at);
  before.forEach((step, i) => {
    if (!step.n) return;
    linked.add(step.n);
    // What came in leads to its next act; an act leads to the one after it.
    const next = before.slice(i + 1).find((s) => s.what === "thought" || s.what === "called");
    join(spot(step.n), next ? spot(next.n) : me);
  });
  for (const step of row.chain.slice(at + 1)) {
    if (!step.n || step.n === row.n) continue;
    linked.add(step.n);
    if (step.what === "said") join(me, spot(step.n), step.t);
    if (step.what === "led") join(me, spot(step.n));
  }
  return { edges: [...new Set(edges)], linked }; // a result and its late answer give the same arrow
}

const Key = ({ kinds }: { kinds: Set<Row["kind"]> }) => (
  <span className="time-key">
    <span>
      <i className="write" /> writing the call
    </span>
    <span>
      <i className="run" /> tool running
    </span>
    <span>
      <i className="mark" /> thought
    </span>
    {(kinds.has("finding") || kinds.has("guidance")) && (
      <span>
        <i className="mark finding" /> sent in
      </span>
    )}
    {kinds.has("announced") && (
      <span>
        <i className="mark announced" /> announced it
      </span>
    )}
    {kinds.has("unsaid") && (
      <span>
        <i className="mark" /> kept to itself
      </span>
    )}
  </span>
);

function tell(x: Row | Span, chart: Chart): string {
  if ("who" in x) {
    const who = x.who === "you" ? "You spoke" : x.cut ? "It spoke and was cut off" : "It spoke";
    return `${stamp(x.t)} ${who} for ${secs(x.t1 - x.t)}${x.text ? `: ${x.text}` : ""}`;
  }
  if (x.kind !== "call") return `${stamp(x.t)} ${KIND[x.kind]}: ${x.text ?? ""}`;
  const why = after(x.chain);
  return `${stamp(x.t)} ${label(x.name)}${why ? `, after ${why}` : ""}: ${status(x).text.toLowerCase()}. ${x.result ?? timing(x, chart)}`;
}
