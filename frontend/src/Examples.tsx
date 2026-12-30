import { useMemo, useState } from "react";
import data from "./examples.json";
import Visits from "./Visits";

type PageKind = "yes" | "partial" | "scripted";
type Mark = "pass" | "fail" | "";

type Card = {
  id: string;
  case: string;
  set: string;
  what: string;
  example: string;
  setup: string;
  chart: string;
  hear: string;
  fail: string;
  page: PageKind;
};

type Score = { mark: Mark; notes: string; visit: string; row: string };

const KEY = "sa-examples-scores";
const EMPTY: Score = { mark: "", notes: "", visit: "", row: "" };
const SETS = ["silent", "senses", "mind", "desk"] as const;
const PAGE_LABEL: Record<PageKind, string> = {
  yes: "live page",
  partial: "standing order",
  scripted: "scripted",
};

function loadScores(): Record<string, Score> {
  try {
    const raw = localStorage.getItem(KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as Record<string, Score>;
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch {
    return {};
  }
}

function saveScores(next: Record<string, Score>) {
  localStorage.setItem(KEY, JSON.stringify(next));
}

function ExampleCard({
  card,
  score,
  onChange,
}: {
  card: Card;
  score: Score;
  onChange: (patch: Partial<Score>) => void;
}) {
  const cls = score.mark ? `example-card mark-${score.mark}` : "example-card";
  return (
    <article className={cls}>
      <div className="example-meta">
        <span className="example-chip">
          {card.set} / {card.case}
        </span>
        <span className={`example-chip page-${card.page}`}>{PAGE_LABEL[card.page]}</span>
      </div>
      <p className="example-line">{card.example}</p>
      <p className="muted" style={{ margin: 0, fontSize: 13 }}>
        {card.what}
      </p>
      <p className="example-block">
        <b>Setup.</b> {card.setup}
      </p>
      <p className="example-block">
        <b>Chart.</b> {card.chart}
      </p>
      <p className="example-block">
        <b>Hear.</b> {card.hear}
      </p>
      <p className="example-block">
        <b>Fail if.</b> {card.fail}
      </p>
      <div className="example-score">
        <div className="example-marks">
          <button
            type="button"
            className={score.mark === "pass" ? "on-pass" : "secondary"}
            onClick={() => onChange({ mark: score.mark === "pass" ? "" : "pass" })}
          >
            Pass
          </button>
          <button
            type="button"
            className={score.mark === "fail" ? "on-fail" : "secondary"}
            onClick={() => onChange({ mark: score.mark === "fail" ? "" : "fail" })}
          >
            Fail
          </button>
        </div>
        <div className="example-ids">
          <label>
            visit
            <input
              value={score.visit}
              onChange={(e) => onChange({ visit: e.target.value })}
              placeholder="from Exact text"
            />
          </label>
          <label>
            row
            <input
              value={score.row}
              onChange={(e) => onChange({ row: e.target.value })}
              placeholder="from Exact text"
            />
          </label>
        </div>
        <textarea
          rows={2}
          value={score.notes}
          onChange={(e) => onChange({ notes: e.target.value })}
          placeholder="Notes"
        />
      </div>
    </article>
  );
}

/** /examples: the visits to play, and every single line behind them. */
export default function Examples() {
  const [lines, setLines] = useState(window.location.hash === "#lines");
  const open = (on: boolean) => {
    setLines(on);
    window.history.replaceState(null, "", on ? "#lines" : window.location.pathname);
  };
  return (
    <div className="shell examples">
      <div className="eyebrow">
        speechagent · /examples · <a href="/patient">free talk</a>
      </div>
      <h1>You are the patient</h1>
      <p className="muted">
        Choose a visit and press Play. The page gives you your lines one by one, sets up what the tools will answer, and checks the
        tool chart while you talk. You judge what you hear.
      </p>
      <div className="tabs">
        <button type="button" className={lines ? "" : "on"} aria-pressed={!lines} onClick={() => open(false)}>
          Visits
        </button>
        <button type="button" className={lines ? "on" : ""} aria-pressed={lines} onClick={() => open(true)}>
          All {data.examples} lines
        </button>
      </div>
      {lines ? <Library /> : <Visits />}
    </div>
  );
}

function Library() {
  const cards = data.cards as Card[];
  const [setFilter, setSetFilter] = useState("all");
  const [pageFilter, setPageFilter] = useState("all");
  const [markFilter, setMarkFilter] = useState("all");
  const [query, setQuery] = useState("");
  const [scores, setScores] = useState<Record<string, Score>>(loadScores);

  const patch = (id: string, next: Partial<Score>) => {
    setScores((prev) => {
      const merged = { ...EMPTY, ...prev[id], ...next };
      const out = { ...prev, [id]: merged };
      saveScores(out);
      return out;
    });
  };

  const visible = useMemo(() => {
    const q = query.trim().toLowerCase();
    return cards.filter((card) => {
      if (setFilter !== "all" && card.set !== setFilter) return false;
      if (pageFilter !== "all" && card.page !== pageFilter) return false;
      const mark = scores[card.id]?.mark || "";
      if (markFilter === "unscored" && mark) return false;
      if (markFilter === "pass" && mark !== "pass") return false;
      if (markFilter === "fail" && mark !== "fail") return false;
      if (q && !`${card.example} ${card.case} ${card.what}`.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [cards, setFilter, pageFilter, markFilter, query, scores]);

  return (
    <>
      <p className="muted">
        For looking something up, or for trying one line in <a href="/patient">free talk</a>. {data.examples} lines from {data.cases}{" "}
        cases. These marks are separate from those of the visits and stay in this browser.
      </p>
      <div className="examples-filters">
        <label>
          set
          <select value={setFilter} onChange={(e) => setSetFilter(e.target.value)}>
            <option value="all">all</option>
            {SETS.map((name) => (
              <option key={name} value={name}>
                {name}
              </option>
            ))}
          </select>
        </label>
        <label>
          page
          <select value={pageFilter} onChange={(e) => setPageFilter(e.target.value)}>
            <option value="all">all</option>
            <option value="yes">live page</option>
            <option value="partial">standing order</option>
            <option value="scripted">scripted</option>
          </select>
        </label>
        <label>
          score
          <select value={markFilter} onChange={(e) => setMarkFilter(e.target.value)}>
            <option value="all">all</option>
            <option value="unscored">unscored</option>
            <option value="pass">pass</option>
            <option value="fail">fail</option>
          </select>
        </label>
        <label>
          search
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="case or line"
          />
        </label>
        <span className="examples-count">
          {visible.length} of {cards.length}
        </span>
      </div>
      <div className="example-grid">
        {visible.map((card) => (
          <ExampleCard
            key={card.id}
            card={card}
            score={scores[card.id] || EMPTY}
            onChange={(next) => patch(card.id, next)}
          />
        ))}
      </div>
    </>
  );
}
