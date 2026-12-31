import { useCallback, useEffect, useRef, useState, type RefObject } from "react";
import {
  MARK,
  asMarkdown,
  checkText,
  loadReason,
  loadResults,
  route,
  storeResult,
  type Beat,
  type Check,
  type Mark,
  type Results,
  type Run,
  type Visit,
} from "./visits";

type Phase = "ready" | "play" | "judge" | "end";
type Props = {
  visit: Visit;
  connected: boolean;
  room: string;
  camera: RefObject<HTMLVideoElement | null>;
  onRow: (n: number) => void;
};

const LEAD: Record<Beat["kind"], string> = { listen: "Listen", say: "Say", do: "Do", wait: "Wait", cue: "Sent to it in secret" };
const SIGN: Record<Check["state"], string> = { ok: "✓", bad: "✕", wait: "…", skip: "–" };

/** The self-view beside the lines, so that the tester sees whether what they hold up is in the picture. */
function Mirror({ camera }: { camera: RefObject<HTMLVideoElement | null> }) {
  const here = useRef<HTMLVideoElement>(null);
  useEffect(() => {
    const id = setInterval(() => {
      const from = camera.current?.srcObject ?? null;
      if (here.current && here.current.srcObject !== from) here.current.srcObject = from;
    }, 500);
    return () => clearInterval(id);
  }, [camera]);
  return <video ref={here} className="coach-mirror" autoPlay muted playsInline aria-label="Your camera" />;
}

/** One visit of /examples, line by line. The server sets the stage and checks the chart; the tester judges by ear. */
export default function ScriptCoach({ visit, connected, room, camera, onRow }: Props) {
  const wanted = visit.scenes.findIndex((s) => s.id === new URLSearchParams(window.location.search).get("scene"));
  const [at, setAt] = useState(Math.max(0, wanted));
  const [phase, setPhase] = useState<Phase>("ready");
  const [beat, setBeat] = useState(0);
  const [take, setTake] = useState(0);
  const [other, setOther] = useState(-1); // which of the other wordings, -1 for the script
  const [run, setRun] = useState<Run | null>(null);
  const [asked, setAsked] = useState(false); // the server has answered at least once
  const [left, setLeft] = useState(0);
  const [note, setNote] = useState("");
  const [results, setResults] = useState<Results>(loadResults);
  const [copied, setCopied] = useState("");

  const scene = visit.scenes[at];
  const beats: Beat[] =
    other < 0
      ? scene.beats
      : [
          ...scene.beats.slice(0, scene.beats.findIndex((b) => b.kind === "say")).filter((b) => b.kind === "do"),
          { kind: scene.others[other].startsWith("(") ? "do" : "say", text: scene.others[other].replace(/^\((.*)\)$/, "$1") },
        ];
  const now = beats[Math.min(beat, beats.length - 1)];
  const mine = run?.ok && run.script === visit.id ? run : null;
  const checks = mine && mine.scene === scene.id && phase !== "ready" ? mine.checks : [];
  const visits = route(loadReason());
  const next = visits[visits.findIndex((v) => v.id === visit.id) + 1];

  const send = useCallback(
    async (path: string, body: object) => {
      try {
        const r = await fetch(`/api/script/${path}`, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ room, ...body }),
          signal: AbortSignal.timeout(5000),
        });
        const got = (await r.json()) as Run;
        if (got.ok) setRun(got);
        return got.ok ? got : null;
      } catch {
        return null; // the lines go on without the checks
      }
    },
    [room],
  );

  useEffect(() => {
    if (!connected) {
      setRun(null);
      setAsked(false);
      setPhase((p) => (p === "end" ? p : "ready"));
      return;
    }
    let stop = false;
    let timer = 0;
    const poll = async () => {
      try {
        const r = await fetch(`/api/script?room=${room}`, { signal: AbortSignal.timeout(4000) });
        const got = (await r.json()) as Run;
        if (stop) return;
        setRun(got);
        setAsked(true);
      } catch {
        /* asked again below */
      }
      if (!stop) timer = window.setTimeout(poll, 700);
    };
    void poll();
    return () => {
      stop = true;
      window.clearTimeout(timer);
    };
  }, [connected, room]);

  const begin = useCallback(
    (index: number, wording = -1) => {
      setAt(index);
      setOther(wording);
      setBeat(0);
      setNote("");
      setTake((n) => n + 1);
      setPhase("play");
      void send("step", { scene: visit.scenes[index].id, start: true, other_words: wording >= 0, beat: 0 });
    },
    [send, visit],
  );
  const show = (index: number) => {
    setAt(index);
    setOther(-1);
    setBeat(0);
    setPhase("ready");
  };

  // On a phone the buttons are below the lines, so a new scene may begin out of sight.
  const box = useRef<HTMLElement>(null);
  useEffect(() => {
    if (box.current && box.current.getBoundingClientRect().top < 0) box.current.scrollIntoView({ block: "start" });
  }, [at, phase]);

  // The first scene opens with its greeting, so it cannot wait for a click.
  const greets = scene.beats[0].kind === "listen";
  useEffect(() => {
    if (connected && asked && phase === "ready" && greets) begin(at);
  }, [connected, asked, phase, greets, at, begin]);

  const go = useCallback(() => {
    if (other < 0) void send("step", { beat: beat + 1 }); // one past the last line: all said
    if (beat + 1 >= beats.length) return setPhase("judge");
    setBeat(beat + 1);
  }, [beat, beats.length, other, send]);

  // Waiting and secret messages go on by themselves.
  const seconds = phase === "play" ? (now.seconds ?? 0) : 0;
  useEffect(() => {
    if (!seconds) return;
    const end = performance.now() + seconds * 1000;
    setLeft(Math.ceil(seconds));
    const id = setInterval(() => {
      const rest = end - performance.now();
      setLeft(Math.max(0, Math.ceil(rest / 1000)));
      if (rest <= 0) {
        clearInterval(id);
        go();
      }
    }, 200);
    return () => clearInterval(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [seconds, beat, take, at]);

  useEffect(() => {
    if (phase !== "play" || seconds) return;
    const key = (e: KeyboardEvent) => {
      if (e.code !== "Space" || e.repeat || (e.target as HTMLElement).closest("button, a, input, textarea, select, summary, .time-box")) return;
      e.preventDefault();
      go();
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [phase, seconds, go]);

  const mark = async (verdict: Mark) => {
    const got = mine && phase !== "ready" ? await send("done", { verdict, note }) : null;
    const why = (got?.checks ?? []).filter((c) => c.state === "bad" || c.state === "wait").map((c) => (c.state === "wait" ? `missing: ${checkText(c)}` : checkText(c)));
    setResults(
      storeResult(scene.id, { mark: verdict, at: Date.now(), chart: got?.verdict ?? "", visit: got?.visit ?? "", row: got?.row ?? 0, note, why: why.join("; ") }),
    );
    if (at + 1 >= visit.scenes.length) return setPhase("end");
    const first = visit.scenes[at + 1].beats[0].kind;
    if (connected && first === "say") begin(at + 1);
    else show(at + 1);
  };

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(asMarkdown(results, [visit]));
      setCopied("Copied");
    } catch {
      setCopied("Could not copy");
    }
    setTimeout(() => setCopied(""), 1800);
  };

  const count = (m: Mark) => visit.scenes.filter((s) => results[s.id]?.mark === m).length;

  return (
    <section className="coach" aria-label="Script" ref={box}>
      <header className="coach-head">
        <div>
          <h1>{visit.title}</h1>
          <p>{visit.question}</p>
        </div>
        <a href="/examples">All visits</a>
      </header>
      <ol className="coach-steps">
        {visit.scenes.map((s, i) => {
          const m = results[s.id]?.mark;
          return (
            <li key={s.id}>
              <button
                type="button"
                className={`dot ${m ?? ""}${i === at && phase !== "end" ? " here" : ""}`}
                aria-current={i === at ? "step" : undefined}
                aria-label={`Scene ${i + 1}, ${s.what}${m ? `, ${MARK[m]}` : ""}`}
                title={s.what}
                onClick={() => show(i)}
              >
                {m === "pass" ? "✓" : m === "fail" ? "✕" : i + 1}
              </button>
            </li>
          );
        })}
      </ol>

      {phase === "end" ? (
        <div className="coach-end">
          <h2>
            {count("pass")} of {visit.scenes.length} passed
          </h2>
          {count("fail") > 0 && (
            <>
              <ul>
                {visit.scenes
                  .filter((s) => results[s.id]?.mark === "fail")
                  .map((s) => (
                    <li key={s.id}>
                      <button type="button" className="story-link" onClick={() => show(visit.scenes.indexOf(s))}>
                        {s.what}
                      </button>
                      {results[s.id].why && <small>{results[s.id].why}</small>}
                    </li>
                  ))}
              </ul>
              <p>
                <b>What to try.</b> {visit.ifNot}
              </p>
            </>
          )}
          <div className="coach-go">
            {next && (
              <a className="button" href={`/patient?script=${next.id}`}>
                Next visit: {next.title}
              </a>
            )}
            <button type="button" className="secondary" onClick={() => void copy()}>
              {copied || "Copy results"}
            </button>
            <a href="/examples">All visits</a>
          </div>
        </div>
      ) : (
        <div className="coach-scene">
          <div className="coach-main">
            <p className="coach-what">
              Scene {at + 1} of {visit.scenes.length}: {scene.what}
            </p>
            {phase === "ready" ? (
              <>
                <ul className="coach-plan">
                  {scene.beats.map((b, i) => (
                    <li key={i} className={b.kind}>
                      <span>{LEAD[b.kind]}</span> {b.text}
                    </li>
                  ))}
                </ul>
                <div className="coach-go">
                  <button type="button" disabled={!connected} onClick={() => begin(at)}>
                    {connected ? "Start scene" : "Connect to start"}
                  </button>
                  <button type="button" className="secondary" onClick={() => void mark("skip")}>
                    Skip
                  </button>
                </div>
              </>
            ) : phase === "play" ? (
              <>
                <div className={`coach-line ${now.kind}`} aria-live="polite">
                  <span>{LEAD[now.kind]}</span>
                  <p>{now.text}</p>
                </div>
                <div className="coach-go">
                  {seconds ? (
                    <span className="coach-count">{left} s</span>
                  ) : (
                    <button type="button" onClick={go}>
                      {now.kind === "listen" ? "It has finished" : "Done"}
                    </button>
                  )}
                  <span className="coach-hint">
                    {beats.length > 1 ? `Step ${beat + 1} of ${beats.length}. ` : ""}
                    {seconds ? "Goes on by itself." : <span className="keys">Space also works.</span>}
                  </span>
                </div>
              </>
            ) : (
              <>
                <div className="coach-judge">
                  <p>
                    <b>It should sound like this.</b> {scene.hear}
                  </p>
                  <p>
                    <b>It fails if:</b> {scene.fail}
                  </p>
                </div>
                <textarea rows={2} value={note} onChange={(e) => setNote(e.target.value)} placeholder="Notes" aria-label="Notes" />
                <div className="coach-go">
                  <button type="button" className="good" onClick={() => void mark("pass")}>
                    Passed
                  </button>
                  <button type="button" className="poor" onClick={() => void mark("fail")}>
                    Failed
                  </button>
                  <button type="button" className="secondary" onClick={() => begin(at, other)} disabled={!connected}>
                    Play it again
                  </button>
                  <button type="button" className="secondary" onClick={() => void mark("skip")}>
                    Skip
                  </button>
                </div>
              </>
            )}
            {mine?.screen && (
              <p className="coach-screen">
                <span>The patient's screen</span>
                {mine.screen}
              </p>
            )}
            {(scene.others.length > 0 || scene.planned.length > 0) && (
              <details className="coach-more">
                <summary>Other wordings and what the tools will say</summary>
                {scene.others.map((x, i) => (
                  <p key={x}>
                    <button type="button" className="story-link" disabled={!connected} onClick={() => begin(at, i)}>
                      {x}
                    </button>
                  </p>
                ))}
                {scene.planned.map((x) => (
                  <p key={x} className="coach-hint">
                    {x}
                  </p>
                ))}
              </details>
            )}
          </div>
          <div className="coach-side">
            {connected && <Mirror camera={camera} />}
            {connected && asked && !mine ? (
              <p className="coach-hint">
                Nothing is checked here: this engine has no tools (MC55_MODE=tools is needed). The lines work all the same.
              </p>
            ) : checks.length ? (
              <>
                <h3>On the chart</h3>
                <ul className="coach-checks">
                  {checks.map((c) => (
                    <li key={`${c.tool}${c.text}${c.row}`} className={c.state}>
                      <i aria-hidden="true">{SIGN[c.state]}</i>
                      <span className="sr">{c.state === "wait" ? "still missing" : c.state}</span>
                      {c.row ? (
                        <button type="button" className="story-link" onClick={() => onRow(c.row!)}>
                          {checkText(c)}
                        </button>
                      ) : (
                        <span>{checkText(c)}</span>
                      )}
                    </li>
                  ))}
                </ul>
                {phase === "judge" && mine?.verdict === "open" && <p className="coach-hint">Something is still missing. Late calls can take a few seconds.</p>}
              </>
            ) : (
              connected && <p className="coach-hint">The checks start with the scene.</p>
            )}
          </div>
        </div>
      )}
    </section>
  );
}
