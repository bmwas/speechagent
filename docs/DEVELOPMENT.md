# Changing the code

[README](../README.md) · [Experiments](EXPERIMENTS.md) · [MiniCPM-o 5.5](MINICPM55.md) · [Other models](BACKENDS.md) · [Operations](OPERATIONS.md) · [Logs](OBSERVABILITY.md) · **Development**

## One turn, end to end

![What runs where](diagrams/architecture.svg)

1. `frontend` sends microphone and camera to LiveKit.
2. `livekit_room.py` hands them to `agent.py`, which owns the session.
3. `barge_in.py` finds your voice, `video.py` or `frame_stack.py` prepares the pictures.
4. The client of the running model sends both on: `minicpm55.py`, `duplex_model.py`, `native_minicpm.py` or `qwen_omni.py`.
5. Speech comes back in pieces. `audio.py` plays them out every 20 ms.
6. With 5.5, a tool call goes to `mse_desk.py`. `tool_chart.py` records what led to it and what came of it.
7. Every step writes a line with `trace.py`.

## Files

```
speechagent/
  docker-compose.yml          sole runtime
  .env                        keys, model, LAN IP, tuning
  agent/src/
    agent.py                  session: LiveKit + engine + VAD + playout
    duplex_model.py           MiniCPM-o Realtime WebSocket
    qwen_omni.py              Qwen3-Omni `/v1/video/chat/stream` + speech out
    token_server.py           the HTTP endpoints below
    livekit_room.py           rtc.Room subscribe / publish
    audio.py                  resample, silence trim, 20 ms clock
    video.py                  RGB → JPEG sampler
    barge_in.py               Silero (LiveKit) or energy VAD + echo-aware interrupt
    native_minicpm.py         OpenBMB `/v1/worker/duplex` client
    minicpm55.py              MiniCPM-o 5.5 llama.cpp-omni `/backend` client
    tool_chart.py             visit tool chart: causal chain for the page and Loki
    captions.py               patient words for the chart (Whisper CPU; model never sees them)
    frame_stack.py            1/4/9 camera frames per 1 s unit
    voices55.py               SophonV2 voice catalog for 5.5
    mse_desk.py               the eleven tools of 5.5, their rules, msestream's form of each call
    mse_cases.py              the 49 cases; prints docs/MINICPM55_CASES.md
    visits.py                 the nine test visits: order, reasons, scenes, live checks; writes frontend/src/visits.json
    mc55_scenes.py            the drawn patient
    mc55_bench.py             runs and scores the scripted tests
    duplex_style.py           how 5.5 is told to use its silent lane
    interview_tools.py        three small tools for a first try (MC55_TOOLSET=trial)
    mse_tools_copy.py         copies msestream's tool list into models/ (never into git)
    voices.py, qwen_speakers.py   voice lists of 4.5 and Qwen
    session_score.py          the numbers of the Session Lab
    session_watchdog.py       4.5 on vLLM: notices a turn without a decision
    tokens.py                 signs the LiveKit room tokens
    trace.py                  SA_TRACE JSON
    logging_setup.py          LOG_LEVEL, quiet WebRTC loggers
  agent/tests/                unit tests, a stand-in engine, rehearse.py
  frontend/                   Vite + React + serve.mjs HTTPS mux (`/patient`)
    src/App.tsx               the page: connect, camera, layout
    src/Greenroom.tsx         waits until the model is loaded, then lets you in
    src/VoicePicker.tsx       choice of voice
    src/FloorMetrics.tsx      who is speaking, seconds, memory
    src/ToolChart.tsx, toolChart.ts   the tool chart
    src/Examples.tsx, Visits.tsx   `/examples`: which visit to play and why; all single lines
    src/ScriptCoach.tsx       a visit on `/patient?script=…`: lines, checks, verdict
    src/visits.ts             types and results of the visits (kept in the browser)
    src/SessionLab.tsx        model, network, last turn, whole session
  livekit/                    SFU config + entrypoint
  model-server/entrypoint.sh  MODEL_NAME → vllm serve --omni
  model-server/deploy/        MiniCPM-o Ada KV/VRAM split YAML
  native-worker/entrypoint.sh Resolves HF snapshot path for the PyTorch worker
  native-worker/Dockerfile    Clones OpenBMB at source.pin SHA (no host submodule required)
  third_party/MiniCPM-o-Demo  OpenBMB submodule (optional on the host)
  scripts/ensure-minicpm-demo.sh  Fill the submodule, or clone the pinned SHA
  scripts/native_probe.py     Worker protocol smoke test (no LiveKit)
  scripts/start_speechagent.sh  default launcher (5.5): all / up / rebuild / down
  scripts/wipe_speechagent.sh   stop this stack, drain Ada; images stay
  scripts/rebuild_changed.sh    same as start_speechagent.sh rebuild
  scripts/mc55.sh               MiniCPM-o 5.5 helper: setup, test, rehearse, voice, mode
  minicpm55/                    llama.cpp-omni engine, supervisor, voice builder
  docker-compose.minicpm55.yml  extra 5.5 services, layered by the launcher
  minicpm55.env                 the 5.5 settings, on top of .env
  docs/                         these pages; docs/diagrams the moving pictures; docs/check.py checks both
  obs/                        Loki, Promtail, Grafana, janitor
  admin-ui/                   Loki export dashboard (`:3390`)
```

## HTTP endpoints

The page reaches them under its own address; `serve.mjs` passes `/api` and `/health` on to the agent on `:8860`.

| Endpoint | Gives |
|---|---|
| `GET /health` | is the agent up, which model, which rooms |
| `GET /api/ready` | may the page connect, and if not, why. On 5.5 this also names the loaded `voice` |
| `GET /api/voices` | the voices of the running model |
| `POST /api/voices/load` | MiniCPM-o 5.5: start loading `?voice=` without opening the room. `{loading:true}` while the engine restarts |
| `POST /api/livekit/token` | a room token. Starts the bot. `?voice=` is required for the patient role; missing voice is 400 and no bot starts. `?script=` loads a test visit |
| `POST /api/livekit/leave` | ends the visit when the last person has left |
| `GET /api/live` | what is happening now, for the strip and the Session Lab |
| `GET /api/tools/chart?room=&visit=&after=` | the tool chart: only what changed since `after`. The last visit stays readable |
| `GET /api/script?room=` | the test visit being played: scene, checks, what it said |
| `POST /api/script/step` | begin a scene (`scene`, `start`, `other_words`) or go to its next line (`beat`). Only scenes of the loaded visit |
| `POST /api/script/done` | the tester's `verdict` and `note`, for the logs |
| `GET :22455/health`, `POST :22455/config` | the 5.5 engine: state; change voice or mode. On the server only |

None of them asks for a login. Keep the ports inside the lab network.

## Tests

```bash
pip install -r agent/requirements.txt pytest          # Python 3.11
(cd agent && python -m pytest -q tests)               # client, tools, chart, cases, against a stand-in engine; one minute
(cd model-server && python -m pytest -q .)            # needs pyyaml
(cd admin-ui && python -m pytest -q tests)            # after pip install -r admin-ui/requirements.txt
(cd frontend && npm ci && npx tsc --noEmit -p . && npm run build && node test-https-location.mjs)
python3 docs/check.py                                 # do the docs still match the code?
scripts/mc55.sh rehearse                              # all 49 cases without a model, in Docker
```

After a change: `scripts/start_speechagent.sh rebuild`, then reload the page. The model stays loaded.

`docs/check.py` fails when a link is dead, or when a setting, event, script, endpoint or `mc55.sh` command is in the code and in no page. Run it before a push.

## Adding a model

1. A client next to `agent/src/minicpm55.py`. It needs what `agent.py` calls on every engine: `start`, `close`, `push_audio`, `offer_frame` or `push_image`, `pull_audio`, `interrupt`, `stream_snapshot`, and `ready` and `generating`.
2. A branch for it in `SpeechSession.__init__` (`agent.py`) and its voices in `/api/voices` (`token_server.py`).
3. A Compose service with its own profile, pinned to the Ada, and `gpu-free` before it.
4. For the scripted tests: a target in `mc55_bench.py`, as `SophonEngine` is.
5. The question it answers, in [EXPERIMENTS.md](EXPERIMENTS.md).

## Changing a diagram

The files in `docs/diagrams` are plain SVG with CSS animation, like msestream's. Edit the text in place. Keep the `prefers-reduced-motion` rule, and keep everything readable when nothing moves.

## References

- [vLLM-Omni MiniCPM-o 4.5 recipe](https://github.com/vllm-project/vllm-omni)
- [vLLM-Omni Realtime Duplex API](https://github.com/vllm-project/vllm-omni/blob/main/docs/serving/realtime_duplex_api.md)
- [Qwen3-Omni-30B-A3B-Instruct AWQ 4-bit (working checkpoint)](https://huggingface.co/cyankiwi/Qwen3-Omni-30B-A3B-Instruct-AWQ-4bit)
- [Qwen2.5-Omni-3B](https://huggingface.co/Qwen/Qwen2.5-Omni-3B) (text-realtime only — do not use for spoken Qwen)
- [vLLM-Omni Streaming Video Input API](https://docs.vllm.ai/projects/vllm-omni/en/latest/serving/video_stream_api/)
- [LiveKit Agents](https://docs.livekit.io/agents/)
- [LiveKit Silero VAD](https://docs.livekit.io/agents/logic/turns/vad/)
- [OpenBMB MiniCPM-o-Demo](https://github.com/OpenBMB/MiniCPM-o-Demo)
- [MiniCPM-o Realtime API](https://minicpmo45.modelbest.cn/docs/en/realtime-api/overview/)
- [MiniCPM-o 5.5 collection](https://huggingface.co/collections/openbmb/minicpm-o-55) / [MiniCPM-o-5_5-gguf](https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf)
- Logging / GPU pin / `/patient` UI patterns from the local `msestream` stack
