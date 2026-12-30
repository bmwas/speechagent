import { useState } from "react";
import {
  MARK,
  REASONS,
  VISITS,
  asMarkdown,
  clearResults,
  loadReason,
  loadResults,
  route,
  storeReason,
  type Results,
  type Visit,
} from "./visits";

const LEAD = { listen: "Listen", say: "Say", do: "Do", wait: "Wait", cue: "Secretly" } as const;

/** What to test today, in which order, and why. */
export default function Visits() {
  const [reason, setReason] = useState(loadReason);
  const [results, setResults] = useState<Results>(loadResults);
  const [copied, setCopied] = useState("");
  const chosen = REASONS.find((r) => r.id === reason);
  const path = route(reason);
  const rest = VISITS.filter((v) => !path.includes(v));
  const marked = Object.values(results);
  const upNext = path.find((v) => v.scenes.some((s) => !results[s.id]));

  const choose = (id: string) => {
    const now = id === reason ? "" : id;
    setReason(now);
    storeReason(now);
  };
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(asMarkdown(results));
      setCopied("Copied");
    } catch {
      setCopied("Could not copy");
    }
    setTimeout(() => setCopied(""), 1800);
  };
  const clear = () => {
    clearResults();
    setResults({});
  };

  return (
    <>
      <section className="why" aria-labelledby="why">
        <h2 id="why">Why are you testing today?</h2>
        <div className="why-list">
          {REASONS.map((r) => (
            <button type="button" key={r.id} className={r.id === reason ? "on" : ""} aria-pressed={r.id === reason} onClick={() => choose(r.id)}>
              {r.label}
            </button>
          ))}
        </div>
        <p>
          {chosen ? (
            <>
              {chosen.why} Play {path.length === 1 ? "this one" : `these ${path.length}, from top to bottom`}, about{" "}
              {path.reduce((n, v) => n + v.minutes, 0)} minutes.
            </>
          ) : (
            "Choose a reason and only the visits worth your time are left. Or go through all nine from top to bottom."
          )}
        </p>
      </section>

      <ol className="path">
        {path.map((v, i) => (
          <VisitCard key={v.id} visit={v} n={i + 1} results={results} first={v === upNext} />
        ))}
      </ol>

      {rest.length > 0 && (
        <details className="path-rest">
          <summary>The other {rest.length === 1 ? "one" : rest.length}, not needed for this</summary>
          <ol className="path">
            {rest.map((v) => (
              <VisitCard key={v.id} visit={v} results={results} />
            ))}
          </ol>
        </details>
      )}

      {marked.length > 0 && (
        <section className="tally">
          <p>
            <b>{marked.filter((r) => r.mark === "pass").length} passed</b>, {marked.filter((r) => r.mark === "fail").length} failed, of{" "}
            {VISITS.reduce((n, v) => n + v.scenes.length, 0)} scenes. Kept in this browser.
          </p>
          <button type="button" className="secondary" onClick={() => void copy()}>
            {copied || "Copy results"}
          </button>
          <button type="button" className="secondary" onClick={clear}>
            Start over
          </button>
        </section>
      )}
    </>
  );
}

function VisitCard({ visit, n, results, first }: { visit: Visit; n?: number; results: Results; first?: boolean }) {
  const done = visit.scenes.filter((s) => results[s.id]).length;
  const failed = visit.scenes.filter((s) => results[s.id]?.mark === "fail").length;
  const state = failed ? "fail" : done === visit.scenes.length ? "pass" : "";
  return (
    <li className={`stop ${state}${first ? " first" : ""}`}>
      <span className="stop-n" aria-hidden="true">
        {n ?? "·"}
      </span>
      <article>
        <header>
          <div>
            <h3>{visit.title}</h3>
            <p className="stop-ask">{visit.question}</p>
          </div>
          <a className={first ? "button" : "button secondary"} href={`/patient?script=${visit.id}`}>
            {done ? "Play again" : "Play"}
          </a>
        </header>
        <p>{visit.why}</p>
        <p className="stop-facts">
          About {visit.minutes} minutes, {visit.scenes.length} {visit.scenes.length === 1 ? "scene" : "scenes"}.
          {visit.props.length ? ` Have ready: ${visit.props.join("; ")}.` : ""}
          {visit.staff ? " Staff only: the patient hints at suicide." : ""}
        </p>
        <ul className="stop-dots">
          {visit.scenes.map((s, i) => {
            const m = results[s.id]?.mark;
            return (
              <li key={s.id}>
                <a
                  className={`dot ${m ?? ""}`}
                  href={`/patient?script=${visit.id}&scene=${s.id}`}
                  title={s.what}
                  aria-label={`Play scene ${i + 1}, ${s.what}${m ? `, ${MARK[m]}` : ""}`}
                >
                  {m === "pass" ? "✓" : m === "fail" ? "✕" : i + 1}
                </a>
              </li>
            );
          })}
        </ul>
        {failed > 0 && (
          <p className="stop-fix">
            <b>What to try.</b> {visit.ifNot}
          </p>
        )}
        <details>
          <summary>Read the script</summary>
          <ol className="stop-script">
            {visit.scenes.map((s) => (
              <li key={s.id}>
                <b>{s.what}</b>
                {s.beats.map((b, i) => (
                  <p key={i} className={b.kind}>
                    <span>{LEAD[b.kind]}</span> {b.text}
                  </p>
                ))}
                <p className="stop-hear">
                  <span>Expect</span> {s.hear}
                </p>
              </li>
            ))}
          </ol>
        </details>
      </article>
    </li>
  );
}
