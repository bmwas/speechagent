import { useCallback, useEffect, useRef, useState } from "react";
import {
  ConnectionState,
  LocalAudioTrack,
  LocalVideoTrack,
  type LocalTrack,
  type RemoteTrack,
  Room,
  RoomEvent,
  Track,
} from "livekit-client";
import { isFailedToFetch, livekitConnectUrl, upgradeLanHttp } from "./upgradeHttps";
import VoicePicker from "./VoicePicker";
import FloorMetrics from "./FloorMetrics";
import SessionLab from "./SessionLab";
import ToolChart from "./ToolChart";
import Greenroom, { type Admission } from "./Greenroom";
import ScriptCoach from "./ScriptCoach";
import { findVisit } from "./visits";
import {
  FALLBACK_VOICES_MINICPM,
  loadStoredVoiceId,
  storeVoiceId,
  type VoiceFamily,
  type VoiceInfo,
} from "./voices";

const ROOM = "default";
const PATH = "/patient";
/** The visit chosen on /examples, if any: /patient?script=story */
const VISIT = findVisit(new URLSearchParams(window.location.search).get("script"));

const AUDIO_CONSTRAINTS: MediaTrackConstraints = {
  channelCount: 1,
  sampleRate: 48000,
  echoCancellation: true,
  noiseSuppression: true,
  autoGainControl: true,
};

const VIDEO_CONSTRAINTS: MediaTrackConstraints = {
  width: { ideal: 960, min: 448 },
  height: { ideal: 540, min: 448 },
  frameRate: { ideal: 15, max: 30 },
};

function isUsableMic(d: MediaDeviceInfo): boolean {
  if (d.kind !== "audioinput" || !d.deviceId) return false;
  if (d.deviceId === "default" || d.deviceId === "communications") return false;
  const label = (d.label || "").toLowerCase();
  if (label.includes("monitor") || label.includes("loopback") || label.includes("stereo mix")) {
    return false;
  }
  return true;
}

function wrapStream(stream: MediaStream): LocalTrack[] {
  const out: LocalTrack[] = [];
  for (const media of stream.getAudioTracks()) {
    const track = new LocalAudioTrack(media, undefined, true);
    track.source = Track.Source.Microphone;
    out.push(track);
  }
  for (const media of stream.getVideoTracks()) {
    const track = new LocalVideoTrack(media, undefined, true);
    track.source = Track.Source.Camera;
    out.push(track);
  }
  return out;
}

function probeCaptureWs(timeoutMs = 4000): Promise<{ ok: boolean; detail: string }> {
  return new Promise((resolve) => {
    let settled = false;
    const finish = (ok: boolean, detail: string) => {
      if (settled) return;
      settled = true;
      resolve({ ok, detail });
    };
    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    let ws: WebSocket;
    try {
      ws = new WebSocket(`${proto}://${window.location.host}/lk-ws-probe`);
    } catch (err) {
      finish(false, err instanceof Error ? err.message : String(err));
      return;
    }
    const timer = window.setTimeout(() => {
      try {
        ws.close();
      } catch {
        /* ignore */
      }
      finish(false, "wss probe timed out");
    }, timeoutMs);
    ws.addEventListener("open", () => {
      window.clearTimeout(timer);
      try {
        ws.close();
      } catch {
        /* ignore */
      }
      finish(true, "101");
    });
    ws.addEventListener("error", () => {
      window.clearTimeout(timer);
      try {
        ws.close();
      } catch {
        /* ignore */
      }
      finish(false, "wss probe error");
    });
  });
}

function gumMessage(err: unknown): string {
  if (err instanceof DOMException) return `${err.name}: ${err.message}`;
  if (err instanceof Error) return err.message;
  return String(err);
}

async function acquireLocalTracks(): Promise<LocalTrack[]> {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: AUDIO_CONSTRAINTS,
      video: VIDEO_CONSTRAINTS,
    });
    return wrapStream(stream);
  } catch {
    /* fall through */
  }
  const videoStream = await navigator.mediaDevices.getUserMedia({
    video: VIDEO_CONSTRAINTS,
    audio: false,
  });
  const audioAttempts: MediaStreamConstraints[] = [
    { audio: AUDIO_CONSTRAINTS, video: false },
    { audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true }, video: false },
    { audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false }, video: false },
    { audio: true, video: false },
  ];
  let devices: MediaDeviceInfo[] = [];
  try {
    devices = await navigator.mediaDevices.enumerateDevices();
  } catch {
    /* ignore */
  }
  for (const d of devices) {
    if (!isUsableMic(d)) continue;
    audioAttempts.push({
      audio: { ...AUDIO_CONSTRAINTS, deviceId: { exact: d.deviceId } },
      video: false,
    });
  }
  let last = "Could not start audio source";
  for (const constraints of audioAttempts) {
    try {
      const audioStream = await navigator.mediaDevices.getUserMedia(constraints);
      return [...wrapStream(videoStream), ...wrapStream(audioStream)];
    } catch (err) {
      last = gumMessage(err);
    }
  }
  videoStream.getTracks().forEach((t) => t.stop());
  throw new Error(
    `Microphone failed (${last}). Chrome on Linux cannot open the "default" input when it is a monitor. Pick a real mic in chrome://settings/content/microphone, then Connect again.`,
  );
}

export default function App() {
  const [error, setError] = useState<string | null>(null);
  const [voiceStatus, setVoiceStatus] = useState<string | null>(null);
  const [state, setState] = useState("idle");
  const [lkOn, setLkOn] = useState(false);
  const [model, setModel] = useState("");
  const [family, setFamily] = useState<VoiceFamily>("minicpm");
  const [voices, setVoices] = useState<VoiceInfo[]>(FALLBACK_VOICES_MINICPM);
  const [voiceId, setVoiceId] = useState("");
  const [lastVoiceId, setLastVoiceId] = useState("");
  const localRef = useRef<HTMLVideoElement>(null);
  const remoteAudioRef = useRef<HTMLAudioElement>(null);
  const lkRoomRef = useRef<Room | null>(null);
  const lkIdentityRef = useRef<string | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const [peerConnection, setPeerConnection] = useState<RTCPeerConnection | null>(null);
  const [ready, setReady] = useState<Admission | null>(null);
  const [needGesture, setNeedGesture] = useState(false);
  const [leftOnPurpose, setLeftOnPurpose] = useState(false);
  const [focus, setFocus] = useState<{ n: number } | null>(null);
  const [signalOk, setSignalOk] = useState(false);
  const [signalDetail, setSignalDetail] = useState("checking browser socket");
  const connectingRef = useRef(false);
  const connectGenRef = useRef(0);
  const voiceLoadGenRef = useRef(0);
  const lastReadyLogRef = useRef("");
  const insecure = typeof window !== "undefined" && !navigator.mediaDevices?.getUserMedia;
  const httpPage = typeof window !== "undefined" && window.location.protocol === "http:";
  const host = typeof window !== "undefined" ? window.location.host : "host";

  useEffect(() => {
    if (upgradeLanHttp()) return;
    if (httpPage) {
      setError(
        `This page is HTTP, so /health 308s onto HTTPS and Chrome reports Failed to fetch. Open https://${host}${PATH} — Advanced → Proceed — then reload.`,
      );
      return;
    }
    let cancelled = false;
    (async () => {
      try {
        const r = await fetch("/health", { signal: AbortSignal.timeout(8000) });
        const j = await r.json();
        if (!cancelled) {
          setModel(j.model || "");
          setError(null);
        }
        try {
          const vr = await fetch("/api/voices", { signal: AbortSignal.timeout(8000) });
          const vj = (await vr.json()) as { ok?: boolean; default?: string; voices?: VoiceInfo[]; family?: VoiceFamily };
          if (!cancelled && vj.ok && Array.isArray(vj.voices) && vj.voices.length) {
            const fam = vj.family || "minicpm";
            setFamily(fam);
            setVoices(vj.voices);
            const stored = loadStoredVoiceId(fam);
            const allowed = new Set(vj.voices.map((v) => v.id));
            setLastVoiceId(allowed.has(stored) ? stored : "");
            setVoiceId((cur) => (cur && allowed.has(cur) ? cur : ""));
          }
        } catch {
          if (!cancelled) {
            const stored = loadStoredVoiceId("minicpm");
            const allowed = new Set(FALLBACK_VOICES_MINICPM.map((v) => v.id));
            setLastVoiceId(allowed.has(stored) ? stored : "");
            setVoiceId((cur) => (cur && allowed.has(cur) ? cur : ""));
          }
        }
      } catch (err) {
        if (cancelled) return;
        const raw = err instanceof Error ? err.message : String(err);
        setError(
          isFailedToFetch(raw)
            ? `Health check could not reach https://${host}/health (Failed to fetch). Accept the self-signed certificate (Advanced → Proceed), then reload. From a laptop use the GPU LAN IP, not 127.0.0.1.`
            : raw,
        );
      }
    })();
    return () => {
      cancelled = true;
      const lk = lkRoomRef.current;
      const identity = lkIdentityRef.current;
      if (identity) {
        fetch("/api/livekit/leave", {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ room: ROOM, identity }),
        }).catch(() => undefined);
      }
      if (lk) lk.disconnect().catch(() => undefined);
    };
  }, [httpPage, host]);

  useEffect(() => {
    if (httpPage) return;
    let cancelled = false;
    const tick = async () => {
      try {
        const r = await fetch(`/api/ready?room=${ROOM}`, { signal: AbortSignal.timeout(8000) });
        const j = (await r.json()) as Admission & { family?: VoiceFamily; model?: string };
        if (cancelled) return;
        setReady(j);
        if (j.model) setModel(j.model);
        if (j.family === "qwen" || j.family === "minicpm") setFamily(j.family);
        // #region agent log
        const readyKey = `${j.admit}|${j.phase}|${j.voice}|${j.model_backend}`;
        if (readyKey !== lastReadyLogRef.current) {
          lastReadyLogRef.current = readyKey;
          fetch("http://127.0.0.1:7859/ingest/c2ccdf04-f488-4a28-ad63-9abfd2818982",{method:"POST",headers:{"Content-Type":"application/json","X-Debug-Session-Id":"728e1c"},body:JSON.stringify({sessionId:"728e1c",hypothesisId:"C",location:"App.tsx:ready",message:"ready snapshot",data:{admit:j.admit,phase:j.phase,voice:j.voice,backend:j.model_backend,message:j.message},timestamp:Date.now()})}).catch(()=>{});
        }
        // #endregion
      } catch {
        /* keep last snapshot */
      }
    };
    void tick();
    const id = window.setInterval(() => void tick(), 1000);
    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
  }, [httpPage]);

  useEffect(() => {
    if (httpPage || insecure || lkOn || state === "connecting") return;
    let cancelled = false;
    const tick = async () => {
      const result = await probeCaptureWs();
      if (cancelled) return;
      setSignalOk(result.ok);
      setSignalDetail(result.ok ? "browser socket ok" : result.detail);
    };
    void tick();
    const id = window.setInterval(() => void tick(), 2000);
    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
  }, [httpPage, insecure, lkOn, state]);

  // Going on to the next visit loads a new page. The room has to be free by then.
  useEffect(() => {
    const leave = () => {
      if (!lkIdentityRef.current) return;
      navigator.sendBeacon(
        "/api/livekit/leave",
        new Blob([JSON.stringify({ room: ROOM, identity: lkIdentityRef.current })], { type: "application/json" }),
      );
    };
    window.addEventListener("pagehide", leave);
    return () => window.removeEventListener("pagehide", leave);
  }, []);

  const attachRemote = (track: RemoteTrack) => {
    if (track.kind === Track.Kind.Audio && remoteAudioRef.current) {
      try {
        if (typeof track.setPlayoutDelay === "function") track.setPlayoutDelay(0.02);
        const hinted = track as unknown as { playoutDelayHint?: number };
        if ("playoutDelayHint" in hinted) hinted.playoutDelayHint = 0;
      } catch {
        /* ignore */
      }
      track.attach(remoteAudioRef.current);
      remoteAudioRef.current.play().catch(() => undefined);
    }
  };

  const loadVoice = useCallback(async (id: string) => {
    const gen = ++voiceLoadGenRef.current;
    const name = voices.find((v) => v.id === id)?.name || id;
    setError(null);
    if (ready?.model_backend && ready.model_backend !== "minicpm55") {
      setVoiceStatus(null);
      return;
    }
    setVoiceStatus(`Loading ${name}. One voice is loaded at a time. Enter unlocks when the engine is ready.`);
    // #region agent log
    fetch("http://127.0.0.1:7859/ingest/c2ccdf04-f488-4a28-ad63-9abfd2818982",{method:"POST",headers:{"Content-Type":"application/json","X-Debug-Session-Id":"728e1c"},body:JSON.stringify({sessionId:"728e1c",hypothesisId:"A",location:"App.tsx:loadVoice",message:"voice selected, starting load",data:{voice:id,loaded:ready?.voice,admit:ready?.admit,backend:ready?.model_backend},timestamp:Date.now()})}).catch(()=>{});
    // #endregion
    try {
      const r = await fetch(`/api/voices/load?voice=${encodeURIComponent(id)}`, {
        method: "POST",
        signal: AbortSignal.timeout(8000),
      });
      const body = (await r.json()) as { ok?: boolean; loading?: boolean; message?: string; error?: string; voice?: string };
      if (gen !== voiceLoadGenRef.current) return;
      // #region agent log
      fetch("http://127.0.0.1:7859/ingest/c2ccdf04-f488-4a28-ad63-9abfd2818982",{method:"POST",headers:{"Content-Type":"application/json","X-Debug-Session-Id":"728e1c"},body:JSON.stringify({sessionId:"728e1c",hypothesisId:"A",location:"App.tsx:loadVoice",message:"voice load response",data:{http:r.status,ok:body.ok,loading:body.loading,voice:body.voice,error:body.error,message:body.message},timestamp:Date.now()})}).catch(()=>{});
      // #endregion
      if (!r.ok || body.ok === false) {
        setVoiceStatus(null);
        setError(body.error || `voice load HTTP ${r.status}`);
        return;
      }
      if (body.loading) {
        setVoiceStatus(body.message || `Loading ${name}. Enter unlocks when the engine is ready.`);
        return;
      }
      setVoiceStatus(null);
    } catch (err) {
      if (gen !== voiceLoadGenRef.current) return;
      setVoiceStatus(null);
      setError(err instanceof Error ? err.message : String(err));
    }
  }, [voices, ready]);

  const connect = useCallback(async () => {
    if (!voiceId) {
      setError("Pick a voice first.");
      return;
    }
    if (connectingRef.current) return;
    connectingRef.current = true;
    const gen = ++connectGenRef.current;
    const mine = () => connectGenRef.current === gen;
    try {
      if (!audioCtxRef.current) {
        const Ctor =
          window.AudioContext ||
          (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
        if (Ctor) audioCtxRef.current = new Ctor({ latencyHint: "interactive", sampleRate: 48000 });
      }
      if (audioCtxRef.current?.state === "suspended") void audioCtxRef.current.resume();
    } catch {
      /* ignore */
    }
    if (upgradeLanHttp()) {
      if (mine()) connectingRef.current = false;
      return;
    }
    if (insecure) {
      setError(
        `Camera/mic APIs are off on ${window.location.origin}. Open https://${window.location.host}${PATH} — Advanced → Proceed — then reload. Do not switch to 127.0.0.1 — that is the GPU box, not this laptop.`,
      );
      if (mine()) connectingRef.current = false;
      return;
    }
    if (ready && !ready.admit) {
      setError(ready.message || "Engine is not ready. Stay in the greenroom.");
      if (mine()) connectingRef.current = false;
      return;
    }
    if (ready?.model_backend === "minicpm55" && typeof ready.voice === "string" && ready.voice !== voiceId) {
      setVoiceStatus(`Loading ${voices.find((v) => v.id === voiceId)?.name || voiceId}. Enter unlocks when the engine is ready.`);
      setError(null);
      if (mine()) connectingRef.current = false;
      return;
    }
    const stale = lkRoomRef.current;
    if (stale) {
      const oldId = lkIdentityRef.current;
      lkIdentityRef.current = null;
      if (oldId) {
        fetch("/api/livekit/leave", {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ room: ROOM, identity: oldId }),
        }).catch(() => undefined);
      }
      try {
        await stale.disconnect();
      } catch {
        /* ignore */
      }
      lkRoomRef.current = null;
    }
    setError(null);
    setState("connecting");
    let localTracks: LocalTrack[] = [];
    let room: Room | null = null;
    try {
      localTracks = await acquireLocalTracks();
      const micTrack = localTracks.find((t) => t.kind === Track.Kind.Audio);
      const micDeviceId = micTrack?.mediaStreamTrack.getSettings().deviceId;
      const tokenUrl = `/api/livekit/token?role=patient&room=${ROOM}&consent=1&voice=${encodeURIComponent(voiceId)}${VISIT ? `&script=${VISIT.id}` : ""}`;
      const r = await fetch(tokenUrl, {
        method: "POST",
        signal: AbortSignal.timeout(20000),
      });
      let body: {
        ok?: boolean;
        url?: string;
        token?: string;
        identity?: string;
        error?: string;
        model?: string;
        voice_id?: string;
        loading?: boolean;
        phase?: string;
      } = {};
      try {
        body = (await r.json()) as typeof body;
      } catch {
        throw new Error(
          r.ok
            ? "token response was not JSON"
            : `token HTTP ${r.status} (not JSON — is the agent up behind this origin?)`,
        );
      }
      if (!r.ok || !body.token) {
        if (r.status === 503) {
          setLeftOnPurpose(false);
        }
        const loadingHold =
          Boolean(body.loading) ||
          (r.status === 503 && body.phase === "waiting_model" && /Loading the voice/.test(body.error || ""));
        // #region agent log
        fetch("http://127.0.0.1:7859/ingest/c2ccdf04-f488-4a28-ad63-9abfd2818982",{method:"POST",headers:{"Content-Type":"application/json","X-Debug-Session-Id":"728e1c"},body:JSON.stringify({sessionId:"728e1c",hypothesisId:"B",location:"App.tsx:connect",message:"token response",data:{http:r.status,loading:body.loading,phase:body.phase,loadingHold,error:body.error,hasToken:Boolean(body.token)},timestamp:Date.now()})}).catch(()=>{});
        // #endregion
        if (loadingHold) {
          for (const t of localTracks) {
            try {
              t.stop();
            } catch {
              /* ignore */
            }
          }
          setVoiceStatus(body.error || "Loading the selected voice. Enter unlocks when the engine is ready.");
          setError(null);
          setState("idle");
          return;
        }
        throw new Error(body.error || `token HTTP ${r.status}`);
      }
      if (body.model) setModel(body.model);
      if (body.voice_id) {
        setVoiceId(body.voice_id);
        storeVoiceId(body.voice_id, family);
      }
      let diag = "";
      try {
        const d = await fetch("/lk-diag", { signal: AbortSignal.timeout(4000) });
        const dj = (await d.json()) as { ok?: boolean; error?: string; upstream?: string };
        if (!dj.ok) {
          throw new Error(
            `LiveKit SFU is not reachable from the capture UI (${dj.upstream || "unknown"}: ${dj.error || d.status}). Signaling is wss://${window.location.host}/rtc — recreate livekit + frontend.`,
          );
        }
        diag = dj.upstream || "";
      } catch (err) {
        if (err instanceof Error && err.message.startsWith("LiveKit SFU is not reachable")) throw err;
        /* /lk-diag is best-effort; Room.connect still tries. */
      }
      const url = livekitConnectUrl(window.location, body.url || "");
      setState(`signaling ${url}${diag ? ` via ${diag}` : ""}`);
      const videoEncoding = { maxBitrate: 1_500_000, maxFramerate: 30 };
      const nextRoom = new Room({
        adaptiveStream: false,
        dynacast: false,
        audioCaptureDefaults: {
          ...(micDeviceId ? { deviceId: { exact: micDeviceId } } : {}),
          autoGainControl: true,
          echoCancellation: true,
          noiseSuppression: true,
          voiceIsolation: false,
        },
        publishDefaults: {
          dtx: false,
          red: false,
          simulcast: false,
          degradationPreference: "maintain-resolution",
          videoEncoding,
          stopMicTrackOnMute: false,
        },
      });
      room = nextRoom;
      lkRoomRef.current = nextRoom;
      lkIdentityRef.current = body.identity || null;
      nextRoom.on(RoomEvent.ConnectionStateChanged, (s: ConnectionState) => {
        if (lkRoomRef.current === nextRoom) setState(s);
      });
      nextRoom.on(RoomEvent.Disconnected, () => {
        if (lkRoomRef.current !== nextRoom) return;
        setLkOn(false);
        setState("disconnected");
        setLeftOnPurpose(true);
      });
      nextRoom.on(RoomEvent.TrackSubscribed, (track) => attachRemote(track));
      nextRoom.on(RoomEvent.TrackUnsubscribed, (track) => track.detach());
      nextRoom.on(RoomEvent.LocalTrackPublished, (pub) => {
        if (pub.track?.kind === Track.Kind.Video && localRef.current) {
          pub.track.attach(localRef.current);
          localRef.current.play().catch(() => undefined);
        }
      });
      await nextRoom.connect(url, body.token, { websocketTimeout: 20000, peerConnectionTimeout: 20000 });
      if (!mine()) {
        try {
          await nextRoom.disconnect();
        } catch {
          /* ignore */
        }
        return;
      }
      try {
        const engine = (nextRoom as unknown as { engine?: { pcManager?: { publisher?: { pc?: RTCPeerConnection } } } }).engine;
        setPeerConnection(engine?.pcManager?.publisher?.pc || null);
      } catch {
        setPeerConnection(null);
      }
      nextRoom.remoteParticipants.forEach((p) => {
        p.trackPublications.forEach((pub) => {
          if (pub.track) attachRemote(pub.track);
        });
      });
      for (const track of localTracks) {
        if (track.kind === Track.Kind.Audio) {
          await nextRoom.localParticipant.publishTrack(track, { source: Track.Source.Microphone });
        } else {
          await nextRoom.localParticipant.publishTrack(track, {
            source: Track.Source.Camera,
            simulcast: false,
            degradationPreference: "maintain-resolution",
            videoEncoding,
          });
          if (localRef.current) {
            track.attach(localRef.current);
            localRef.current.play().catch(() => undefined);
          }
        }
      }
      if (nextRoom.localParticipant.audioTrackPublications.size === 0) {
        throw new Error("Microphone track did not publish");
      }
      setLkOn(true);
      setNeedGesture(false);
      setError(null);
      setVoiceStatus(null);
    } catch (err) {
      for (const t of localTracks) {
        try {
          t.stop();
        } catch {
          /* ignore */
        }
      }
      if (!mine()) return;
      const raw = err instanceof Error ? err.message : String(err);
      const name = err instanceof DOMException ? err.name : "";
      const signalFail = /signal connection|timed out \(signal\)|websocket/i.test(raw);
      const gesture = name === "NotAllowedError" || /Permission denied|user gesture|The request is not allowed/i.test(raw);
      if (gesture) setNeedGesture(true);
      if (signalFail) {
        setNeedGesture(true);
        setSignalOk(false);
      }
      const msg = isFailedToFetch(raw)
        ? `Connect failed (Failed to fetch). LiveKit signaling is same-origin wss://${window.location.host}/rtc — accept the self-signed cert, stay on this host (not 127.0.0.1 from a laptop), then Connect again. (${raw})`
        : signalFail
          ? `${raw}. Chrome never finished wss://${window.location.host}/rtc. LiveKit itself is up — do not recreate it. Reload this tab, Advanced → Proceed, then click Enter.`
          : raw;
      setError(msg);
      setState("idle");
      setLkOn(false);
      setPeerConnection(null);
      const lk = lkRoomRef.current;
      const identity = lkIdentityRef.current;
      if (lk === room || lkRoomRef.current == null) {
        lkRoomRef.current = null;
        lkIdentityRef.current = null;
        if (identity) {
          fetch("/api/livekit/leave", {
            method: "POST",
            headers: { "content-type": "application/json" },
            body: JSON.stringify({ room: ROOM, identity }),
          }).catch(() => undefined);
        }
        if (lk) lk.disconnect().catch(() => undefined);
      }
    } finally {
      if (mine()) connectingRef.current = false;
    }
  }, [insecure, voiceId, family, ready, voices]);

  const disconnect = useCallback(async () => {
    const lk = lkRoomRef.current;
    lkRoomRef.current = null;
    const identity = lkIdentityRef.current;
    lkIdentityRef.current = null;
    setLkOn(false);
    setPeerConnection(null);
    setLeftOnPurpose(true);
    if (identity) {
      fetch("/api/livekit/leave", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ room: ROOM, identity }),
      }).catch(() => undefined);
    }
    if (lk) {
      try {
        await lk.disconnect();
      } catch {
        /* ignore */
      }
    }
    setState("idle");
  }, []);

  const connected = state !== "idle" && state !== "disconnected";
  const voiceLocked = connected; // Includes "connecting" since it's neither "idle" nor "disconnected"
  const voiceChosen = Boolean(voiceId);
  const voiceName = voices.find((v) => v.id === voiceId)?.name;
  const lastVoiceName = voices.find((v) => v.id === lastVoiceId)?.name;
  const admitted = Boolean(ready?.admit);
  const v55 = ready?.model_backend === "minicpm55";
  const knowsLoadedVoice = typeof ready?.voice === "string";
  const voiceLoaded = !voiceChosen
    ? false
    : !v55 || !knowsLoadedVoice
      ? admitted
      : Boolean(admitted && ready?.voice === voiceId);
  const showGreenroom = !leftOnPurpose && !lkOn;

  useEffect(() => {
    if (!voiceChosen || !v55) return;
    if (voiceLoaded) {
      setVoiceStatus(null);
      return;
    }
    setVoiceStatus(
      (cur) =>
        cur ||
        `Loading ${voiceName || voiceId}. One voice is loaded at a time. Enter unlocks when the engine is ready.`,
    );
  }, [voiceChosen, voiceLoaded, v55, voiceName, voiceId]);

  const picker = (
    <VoicePicker
      voices={voices}
      selectedId={voiceId}
      disabled={voiceLocked}
      family={family}
      lastUsedName={lastVoiceName}
      onSelect={(id) => {
        setVoiceId(id);
        storeVoiceId(id, family);
        setError(null);
        void loadVoice(id);
      }}
    />
  );

  return (
    <div className="shell">
      <div className="patient-layout has-lab">
        <div className="patient-main">
          <div className="eyebrow">
            speechagent · livekit · /patient · <a href="/examples">test visits</a>
          </div>
          {VISIT ? (
            <ScriptCoach visit={VISIT} connected={lkOn} room={ROOM} camera={localRef} onRow={(n) => setFocus({ n })} />
          ) : (
          <>
          <h1>Talk to the agent</h1>
          <p className="muted">
            Headphones on. Pick a voice in the greenroom, then Enter. LiveKit and the agent stay closed
            until you choose one.
            {model ? ` Model: ${model}.` : ""}
            {voiceName ? ` Voice: ${voiceName}.` : ""} To test it with a script, choose a visit on{" "}
            <a href="/examples">/examples</a>.
          </p>
          </>
          )}
          {insecure || httpPage ? (
            <div className="warn">
              Stay on <code>https://{host}{PATH}</code> — Advanced → Proceed — then reload. HTTP is not
              a secure context, so camera/mic stay blocked.
            </div>
          ) : null}
          {showGreenroom || lkOn ? null : picker}
          <div className="row">
            <button
              type="button"
              onClick={() => void connect()}
              disabled={
                state === "connecting" ||
                !voiceChosen ||
                ((!admitted || !signalOk || !voiceLoaded) && !lkOn && !leftOnPurpose)
              }
            >
              {connected ? "Reconnect" : "Connect"}
            </button>
            <button type="button" className="secondary" onClick={() => void disconnect()} disabled={!lkOn && state === "idle"}>
              Disconnect
            </button>
            <span className="status">transport: {state}</span>
          </div>
          <FloorMetrics connected={lkOn} room={ROOM} />
          <ToolChart connected={lkOn} room={ROOM} camera={localRef} focus={focus} />
          {voiceStatus && !error && !lkOn ? <p className="muted">{voiceStatus}</p> : null}
          {error && !lkOn ? <p className="muted">error: {error}</p> : null}
          <div className="previews">
            <div className="tile">
              <h2>self-preview (local)</h2>
              <video ref={localRef} autoPlay muted playsInline />
            </div>
            <div className="tile">
              <h2>agent audio</h2>
              <video autoPlay playsInline />
            </div>
          </div>
        </div>
        <aside className="patient-lab">
          <SessionLab connected={lkOn} room={ROOM} peerConnection={peerConnection} />
        </aside>
      </div>
      <audio ref={remoteAudioRef} autoPlay playsInline />
      {showGreenroom ? (
        <Greenroom
          ready={ready}
          error={error}
          status={voiceStatus}
          connecting={state === "connecting" || connectingRef.current}
          needGesture={needGesture}
          signalOk={signalOk}
          signalDetail={signalDetail}
          voicePicker={picker}
          voiceChosen={voiceChosen}
          voiceLoaded={voiceLoaded}
          voiceName={voiceName}
          insecure={insecure || httpPage}
          host={host}
          onEnter={() => void connect()}
          brief={
            VISIT && (
              <div className="brief">
                <b>{VISIT.title}</b>
                <p>{VISIT.question}</p>
                {VISIT.props.length > 0 && <p>Have ready: {VISIT.props.join("; ")}.</p>}
                <a href="/examples">Choose another visit</a>
              </div>
            )
          }
        />
      ) : null}
    </div>
  );
}
