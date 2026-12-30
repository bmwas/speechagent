# Real-Time Omni Speech Agent

Talk to **MiniCPM-o 4.5**, **MiniCPM-o 5.5**, or **Qwen3-Omni-30B-A3B** in the browser. The agent hears you, sees your camera, and answers in speech over LiveKit. Inference runs on the remote **RTX 6000 Ada (48 GB, CUDA index 1)**. (Qwen2.5-Omni is text-realtime only — vLLM-Omni does not stream its audio — so the realtime Qwen path is Qwen3-Omni.) **MiniCPM-o 5.5 is the default backend.** Start it with `scripts/start_speechagent.sh`; `.env` is not edited.

Everything starts and stops with Docker Compose. Grafana shows every agent action. `docker compose down` **deletes all logs**.

## Start (GPU box, MiniCPM-o 5.5)

```bash
scripts/start_speechagent.sh all          # wipe this stack + Ada, build, start 5.5, print URLs
scripts/start_speechagent.sh up           # start or resume 5.5
scripts/start_speechagent.sh rebuild      # after a code change; the 5.5 model stays loaded
scripts/rebuild_changed.sh                # same as rebuild
scripts/wipe_speechagent.sh               # stop speechagent, drain Ada; images and msestream stay
scripts/start_speechagent.sh down|status|logs
```

Wipe does **not** delete Docker images, BuildKit cache, `./models`, or other projects. Qwen / 4.5: `scripts/start_speechagent.sh up --backend vllm` or `--backend native`. Tests, voices, and mode stay on `scripts/mc55.sh`.

## Best so far (locked 2026-10-24)

This is the first native MiniCPM-o duplex setup that actually held a conversation on Ada. Restore point: git tag **`best-so-far`**. Do not “tune” the listen head or the worker pin without a new tag.

**Stack (Ada)**

- `MODEL_BACKEND=native` + `COMPOSE_PROFILES=native` + `MODEL_BASE_URL=http://127.0.0.1:22400`
- LiveKit is still the only browser/media path. Do not add the OpenBMB gateway.
- Worker: OpenBMB MiniCPM-o-Demo `47709a9210dfd71afa76c058e017fc8c4db5c8d2`, **`minicpmo-utils[all]==1.0.6`** (1.0.7 crashes: missing `config.yaml` / `hift_original.pt`)
- Weights: HF snapshot `openbmb/MiniCPM-o-4_5` mounted whole (blobs + snapshot symlinks) at `/weights`
- VAD: `VAD_BACKEND=silero` (LiveKit bundled Silero, standalone — not AgentSession)

**Native duplex knobs (leave these)**

| Knob | Value | Why |
|---|---|---|
| `NATIVE_CHUNK_MS` | `1000` | OpenBMB 1 s float32 unit. Not optional. |
| `NATIVE_SESSION_S` | `300` | Reconnect cap so KV cannot grow forever. |
| `NATIVE_TTS_REF_MAX_S` | `10` | Token2Wav clone clip. 15 s hard-fails (OpenBMB #11). |
| `NATIVE_LISTEN_PROB_SCALE` | `1.0` | OpenBMB default. **`<1` makes the model ramble and never return the floor.** |
| `NATIVE_SPEAK_YIELD_N` | `10` | After ~10 s of continuous speak, `force_listen` closes the turn. The worker will not emit `<\|listen\|>` until `current_turn_ended`. |
| `NATIVE_SPEAK_BARGE_N` | `2` | Two 1 s user-RMS chunks while speaking → `force_listen` (Silero often stays echo-held). |
| `NATIVE_LISTEN_LOCK_N` | `5` | Five listen units while the user is still talking → reconnect (`listen_lock`). |
| `force_listen_count` | `3` | Startup protection only (first 3 units). Not a barge-in control. |
| `VIDEO_FPS` / `VIDEO_MAX_SIDE` | `1` / `448` | Higher FPS makes MiniCPM babble (OpenBMB #49). |
| `VAD_START_SECS` / `VAD_STOP_SECS` | `0.15` / `0.80` | Silero edges. Native has **no commit** on stop. |
| `PLAYOUT_HOLD_S` | `0.40` | Tail after generation stops. Gaps while generating are silence, not rebuffer. |
| `AUDIO_SOURCE_QUEUE_MS` | `80` | Shallow LiveKit speaker queue so barge-in is tens of ms. |

**What broke on the way here (do not re-introduce)**

- `listen_prob_scale=0.6` → endless monologue, user speech ignored (`turn.barge_in=0`).
- Draining `_out` on every `<\|listen\|>` → chopped the first reply’s tail.
- `minicpmo-utils` 1.0.7 → Token2Wav `FileNotFoundError`.
- Compose build context inside an empty `third_party/MiniCPM-o-Demo` submodule → `lstat .../docker` bake failure. Image clones the pin from `native-worker/`.

Bring it up on Ada: `docker compose --profile native up -d --build`. Recreate **agent** only when the client changes; recreate **minicpm-worker** only when the pin or `minicpmo-utils` version changes.

## Qwen3-Omni working (locked 2026-10-25)

First vLLM-Omni Qwen path that actually held a spoken conversation on Ada. Restore point: git tag **`qwen3-omni-working-2026-10-25`**. MiniCPM native duplex is still tag **`best-so-far`**.

**Model we used**

- Hugging Face: **`cyankiwi/Qwen3-Omni-30B-A3B-Instruct-AWQ-4bit`**
- Family: Qwen3-Omni-30B-A3B-Instruct (MoE). Thinker is 4-bit AWQ; talker + code2wav stay BF16.
- No smaller Qwen3-Omni exists. Qwen2.5-Omni is **not** a realtime-audio option (text only over `/v1/video/chat/stream`).

**Stack (Ada)**

- `MODEL_BACKEND=vllm` + `COMPOSE_PROFILES=vllm` + `MODEL_BASE_URL=http://127.0.0.1:8199`
- Endpoint: `/v1/video/chat/stream` (live `video.frame` + `audio.chunk`, `video.query` on VAD stop)
- Deploy: `model-server/deploy/qwen3_omni.yaml` (all 3 stages on cuda:0, `enforce_eager`, `max_num_seqs=1`)
- Voice: `QWEN_SPEAKER=Chelsie` (built-in; `Ethan` is the male option)
- VAD: `VAD_BACKEND=silero`, start `0.15` s / stop `0.80` s

**Stage token caps (leave these)**

| Stage | Role | `max_model_len` / `max_num_batched_tokens` |
|---|---|---|
| 0 | thinker (4-bit MoE) | `8192` / `8192` |
| 1 | talker (BF16) | `8192` / `8192` |
| 2 | code2wav (BF16) | `32768` / `32768` |

**What broke on the way here (do not re-introduce)**

- Stage 2 without `max_model_len` → checkpoint default **65536** vs `max_num_batched_tokens=32768` → orchestrator crash, port 8199 never listens.
- Qwen2.5-Omni on this endpoint → text then silence (`codec ids empty after stripping boundary tokens`).
- Talking while stages load → hung turn. Wait for `qwen.ready`.

Bring it up on Ada: `docker compose --profile vllm up -d --build`. Recreate **model-server** after any `qwen3_omni.yaml` change; recreate **agent** after client changes.

## MiniCPM-o 5.5 (4-bit GGUF, full duplex)

llama.cpp-omni serving `openbmb/MiniCPM-o-5_5-gguf` on one Ada. True full duplex: one unit a second, both directions. `tools` mode thinks and calls tools beside speech; `plain` mode is speech only. Details and the scripted tests: [docs/MINICPM55.md](docs/MINICPM55.md).

**Stack (Ada)**

- `MODEL_BACKEND=minicpm55` + `COMPOSE_PROFILES=minicpm55` + `MODEL_BASE_URL=http://127.0.0.1:22455`, set by [`minicpm55.env`](minicpm55.env). Do **not** put these in `.env`.
- Engine: llama.cpp-omni at pin `0f7114f0`, CUDA arch 89, default quant **`Q4_K_M`** (~21 GB file). `Q8_0` is tight on 48 GB.
- Supervisor `:22455` (`/health`, `/config`); engine websocket `:22456/backend`. Both bind loopback only.
- LiveKit is still the only browser/media path. The patient page is the usual `https://<MSE_LAN_IP>:6173/patient`.
- Voices: seven SophonV2 recordings copied from msestream (`prentiss` default). The engine loads **one voice at start**; a change reloads it (a minute or two).
- Camera: the engine takes one picture per second. `MC55_VIDEO_STACK=1|4|9` packs that many frames into the picture. Default stack 4, detail `low`.
- VAD: `VAD_BACKEND=silero`. Default barge-in is client-side (`MC55_BARGE=client`): about a second of the patient's voice over the bot silences it; a short "mm-hm" does not.

**5.5 knobs (in `minicpm55.env`)**

| Knob | Value | Why |
|---|---|---|
| `MC55_QUANT` | `Q4_K_M` | Fits the 48 GB Ada. `Q8_0` needs `MC55_CTX=32768` and a new `setup`. |
| `MC55_CTX` | `131072` | Visit memory in tokens (~15 min with camera). Lower if load OOMs. |
| `MC55_MODE` | `tools` | Thinking + tools beside speech. `plain` is speech only. |
| `MC55_VOICE` | `prentiss` | First start only. After that the page or `scripts/mc55.sh voice` decides. |
| `MC55_VIDEO_STACK` | `4` | Frames packed into the one picture the engine takes each second. |
| `MC55_VIDEO_DETAIL` | `low` | 64 vision tokens a second in total. `high` is slower. |
| `MC55_PICTURE_PREP` | `cpu` | Proven resize path. `gpu` is newer. |
| `MC55_BARGE` | `client` | `model` lets the model alone decide when to stop. |
| `MC55_BARGE_AFTER_S` | `0.7` | Seconds of the patient's voice that silence it. |
| `MC55_TOOLSET` | `lean` | Nine of msestream's interviewer tools with short calls, and `look_closer`. `msestream` is its own list; `trial` the three small ones. |
| `MC55_STYLE` | `quiet` | Thinks and calls tools without a word about it, also while the patient talks. `quick` and `card` are the alternatives; `scripts/mc55.sh test styles` compares them. |
| `MC55_THINK` | `on` | May think, in silence. `off`: calls only. |
| `MC55_CAPTIONS` | `1` | Writes the patient's words beside the tool calls (page and Loki), with Whisper on the CPU. The model never sees them. |
| `PLAYOUT_START_MS` / `PLAYOUT_REBUFFER_MS` | `250` / `250` | Speech arrives in one-second pieces. |

Bring it up on Ada (GPU box only). `.env` stays on the current Qwen/4.5 values; the launcher layers `minicpm55.env`:

```bash
cd /opt/speechagent
scripts/start_speechagent.sh all              # wipe this stack + Ada, setup if needed, start 5.5
```

First-time setup (if you prefer the steps by hand): `scripts/mc55.sh setup /path/to/msestream`, then `scripts/mc55.sh voices`, then `scripts/start_speechagent.sh up`.

Then open `https://<MSE_LAN_IP>:6173/patient` from a laptop on the LAN. Grafana **Agent traces** should show `mc55.engine.ready`, then `mc55.session_open` → `mc55.unit` → `mc55.first_audio`. **Ada GPU** is the 48 GB fit check.

```bash
scripts/start_speechagent.sh status           # engine /health + compose ps
scripts/start_speechagent.sh logs             # engine + agent; full engine log is models/minicpm55/logs/engine.log
scripts/start_speechagent.sh rebuild          # after a code change; the model stays loaded
scripts/mc55.sh mode tools|plain
scripts/mc55.sh voice prentiss
scripts/mc55.sh test                          # scripted tests; close the page first
scripts/mc55.sh test silent senses mind       # thinking and calling in silence, its own eyes and ears, reasoning
scripts/mc55.sh rehearse                      # the same cases without the model, to see what to expect
scripts/start_speechagent.sh down             # stop 5.5
```

### Testing MiniCPM-o 5.5 (49 cases)

The real model has not run these cases yet. First GPU run is on the Ada. Every case is listed in [docs/MINICPM55_CASES.md](docs/MINICPM55_CASES.md). Any announcement of silent work ("Let me check", "one moment", "hmm") is a fail.

Bring-up stays `scripts/start_speechagent.sh up` (or `all` from scratch). After a code change: `scripts/start_speechagent.sh rebuild`.

Run in this order:

1. `scripts/mc55.sh rehearse good silent` — no model; checks the harness. A perfect stand-in should pass.
2. `scripts/mc55.sh test silent senses mind --repeat 1` — page closed, about 12 minutes, the real model.
3. `scripts/mc55.sh test styles --repeat 1` — only if something was announced aloud. It names the wording to put in `minicpm55.env`.

| Set | Cases | What it checks |
|---|---|---|
| `silent` | 8 | thinking and calling beside speech, during the patient's speech, and in silence |
| `senses` | 12 | gestures, faces, things held up, writing, a drawn clock, a second person, a voice, a phone |
| `mind` | 8 | serial sevens, remembered words, the date, two stories, a corrected answer, a topic kept for later |
| `desk` | 21 | everyday visit moments, most of them ones SophonV2 got wrong |

On the page: talk for about half a minute about yourself and watch the **tool chart** under the status strip. Notes must appear while you talk. If it says "Let me check" aloud, that is a fail. Each call card shows what had come in, what it thought, the call, what came back, when the model got it, and what followed. The same chain is in Loki as `mc55.chain`. Live visits keep `TRACE_ASYNC_WRITE=1` so those lines enqueue and do not block the unit loop.

Grafana (`http://<MSE_LAN_IP>:3300`, dashboard **Agent traces**, panel **why it called, and what came of it**):

```
{compose_project="speechagent", event="mc55.chain"}
{compose_project="speechagent", event="mc55.tool_call"}
{compose_project="speechagent", event="mc55.you"}
{compose_project="speechagent", event="mc55.tool_in"}
{compose_project="speechagent", event="mc55.filler"}
{compose_project="speechagent", event="mc55.leak"}
{compose_project="speechagent", event="mc55.look"}
{compose_project="speechagent", event="vad.bot_cut_in"}
{compose_project="speechagent", event="mc55.case_fail"}
{compose_project="speechagent", event="mc55.test_done"}
```

Traces go through the async `SA_TRACE` writer (`TRACE_ASYNC_WRITE=1`); they do not block the unit loop. Reports: `mc55-results/<run>/report.md`. Full log dump: admin UI `http://<MSE_LAN_IP>:3390` or Loki `:3310`. Verbose llama.cpp-omni output stays in `models/minicpm55/logs/engine.log`, not Loki.

Going back to Qwen/4.5: `scripts/start_speechagent.sh down`, then `scripts/start_speechagent.sh up --backend vllm`. The Ada holds **one** of these models at a time.

## Architecture

```
Browser  https://<GPU-LAN>:6173/patient
   HTTP :6173 308s to HTTPS on the same host:port
   wss://<same>/rtc  -->  LiveKit SFU (:8880, host net, ICE=MSE_LAN_IP)
                              |
                         Python agent (:8860)
                              |
                   vLLM-Omni (:8199)  OR  MiniCPM-o-Demo worker (:22400)
                   OR MiniCPM-o 5.5 llama.cpp-omni (:22455/:22456)
                              |
                    RTX 6000 Ada 48 GB (device 1)  — one backend at a time

stdout SA_TRACE  -->  Promtail  -->  Loki (:3310)  -->  Grafana (:3300)
                                                     -->  Admin UI (:3390)
```

msestream keeps `:5173` / `:7860` / `:7880` / `:3000` / `:3100`. This stack uses the offsets above so both can listen at once. They still **share Ada GPU 1** — two omni models can OOM.

| Service | Role |
|---|---|
| `livekit` | Self-hosted SFU. Host network so ICE/TURN advertise the GPU LAN IP. |
| `model-server` | `vllm/vllm-omni:v0.30.0` (prebuilt, includes flash-attn). Pinned to Ada GPU. Profile **`vllm`**. |
| `minicpm-worker` | OpenBMB MiniCPM-o-Demo PyTorch worker (`/v1/worker/duplex`). Profile **`native`**. Not started with vLLM. |
| `minicpm55-engine` | llama.cpp-omni + supervisor for MiniCPM-o 5.5 GGUF. Profile **`minicpm55`**, started by `scripts/start_speechagent.sh`. Not started with vLLM or native. |
| `agent` | Joins the room as a bot, streams A/V into the model, publishes speech back. |
| `frontend` | Same capture-ui mux as msestream, on **:6173** host network, SPA at `/patient`, proxies `/api` and `/rtc` to loopback. |
| `loki` / `promtail` / `grafana` | Log pipeline. Anonymous Grafana Admin. |
| `admin-ui` | Download all Loki logs as `.ndjson.txt` (and a 9.99 MB-split zip). Anonymous on `:3390`. |
| `gpu-stats` | Host `nvidia-smi` sampler (query only, no VRAM). `SA_TRACE gpu.sample` / `gpu.summary` / `gpu.verdict` → Grafana **Ada GPU**. |
| `log-collector` | Copies container stdout into `./logs/*.log`. |
| `log-janitor` | On `compose down` (SIGTERM), deletes everything under `./logs/`. |

## What Compose does

On the GPU server, **`scripts/start_speechagent.sh all` is the entire install** for MiniCPM-o 5.5 (default). Qwen/vLLM is `scripts/start_speechagent.sh up --backend vllm`; native 4.5 is `--backend native`. You do not install Python, Node, vLLM, LiveKit, or model weights on the host. See [MiniCPM-o 5.5](#minicpm-o-55-4-bit-gguf-full-duplex).

That one command:

1. Builds `agent` (Python 3.11 + LiveKit SDK) inside Docker
2. Builds `frontend` (`npm ci` + Vite + `serve.mjs` HTTPS mux on :6173) and mints a self-signed TLS cert (SAN includes `MSE_LAN_IP`)
3. Pulls `livekit/livekit-server:v1.9.0`, `vllm/vllm-omni:v0.30.0` (flash-attn included), Loki, Promtail, Grafana
4. Pins vLLM to the Ada GPU (`ADA_GPU_INDEX`, default host index **1**)
5. Downloads HuggingFace weights into `./models` (kept across `down`)
6. Starts LiveKit on host network so ICE/TURN advertise `MSE_LAN_IP`
7. Starts Promtail → Loki → Grafana → admin-ui (`:3390`); `log-collector` copies stdout into `./logs`
8. On `docker compose down`, `log-janitor` **deletes `./logs`** (weights stay)

Do **not** run Compose on a laptop or any host without the Ada GPU.

## Prerequisites (GPU server)

- Docker Compose v2 + **NVIDIA Container Toolkit**
- CUDA map matching msestream: index `0` = Blackwell, index `1` = **RTX 6000 Ada 48 GB**
- This repo copied onto that box; edit `.env` there
- `HUGGINGFACE_TOKEN` already in the GPU-box `~/.bashrc` — Compose passes it through (do not paste the token into `.env`)
- From a laptop you only open the HTTPS UI

VRAM: MiniCPM-o 4.5 ~12–20 GB on vLLM, ~21.5 GB on the native PyTorch worker; Qwen3-Omni-30B-A3B 4-bit ~18 GB thinker + BF16 talker/code2wav (~0.85 of the card); MiniCPM-o 5.5 Q4_K_M ~21 GB weights plus KV (default `MC55_CTX=131072`). The 48 GB Ada holds one of these, not two.

## Run on the GPU server

Copy from a laptop:

```bash
./scripts/ensure-minicpm-demo.sh   # MiniCPM-o-Demo submodule, or clone the pinned SHA
rsync -az --delete --exclude node_modules --exclude dist --exclude logs \
  ./speechagent/ gpu-box:/opt/speechagent/
```

SSH to the GPU box and run **all** of the following there:

```bash
cd /opt/speechagent

# 1. Confirm Ada is index 1 (change ADA_GPU_INDEX in .env if not)
nvidia-smi -L

# 2. LAN IP the laptop can ping (ICE/TURN)
hostname -I | awk '{print $1}'
# paste that value into MSE_LAN_IP and LIVEKIT_NODE_IP in .env
# HUGGINGFACE_TOKEN is already in ~/.bashrc — compose interpolates it.

# 3. Start everything (images, builds, GPU, weights, TLS, logs)
# gpu-free stops msestream llama.cpp / interviewer-engine on Ada first.
docker compose up -d --build

# 4. Watch first-boot weight download / CUDA init
docker compose logs -f model-server
# Ctrl-C when you see the server listening on :8199 (can take several minutes)

docker compose ps
curl -sS http://127.0.0.1:8860/health
```

Open from a **laptop on the LAN** (not `127.0.0.1` of the GPU box):

- Patient UI: `https://<MSE_LAN_IP>:6173/patient` — Chrome **Advanced → Proceed** (self-signed)
- HTTP on the **same** `:6173` 308s to that HTTPS URL (never to 127.0.0.1, never drops the port)
- LiveKit signaling is same-origin `wss://<MSE_LAN_IP>:6173/rtc`
- Click **Connect**, allow camera + mic, headphones on, talk
- Grafana: `http://<MSE_LAN_IP>:3300` (anonymous Admin). **Not** msestream `:3000`.
  - **Agent logs** (home dashboard) — model-server KV/CUDA errors + per-service stdout
  - **Agent traces** — `SA_TRACE` events (`duplex.*`, `mc55.*`, barge-in, video.frame)
  - **Realtime stream** — duplex (`duplex.video_attach` → `duplex.first_audio`), Qwen (`qwen.video_frame` → `qwen.request` → `qwen.first_audio`), or MiniCPM-o 5.5 (`mc55.session_open` → `mc55.unit` → `mc55.first_audio`) then playout (`lane=stream`)
  - **Ada GPU** — VRAM / util / power over time plus sampler-computed 1m/5m/15m avg, p50, p95, peak, min headroom, duty cycle (`/d/speechagent-gpu`)
- Admin: `http://<MSE_LAN_IP>:3390` — **Export all Loki logs** (`.ndjson.txt`) or **Export split loki logs** (zip of `.ndjson.txt` parts, each at most 9.99 MB). 24h lookback. Grafana Explore is capped at 5000 lines; this dump pages past that. `docker compose down` still wipes `./logs`.

msestream `/patient` stays at `:5173`. This agent is `:6173`.

Stop (this **wipes `./logs`**, keeps `./models`):

```bash
docker compose down
```

If MiniCPM-o 5.5 is the running backend, stop it with `scripts/start_speechagent.sh down` so the layered compose file is included. Then `scripts/start_speechagent.sh up --backend vllm` brings Qwen/4.5 back.

## Compose commands (GPU server only)

| Command | What it does |
|---|---|
| `scripts/start_speechagent.sh all` | Wipe this stack + Ada, build, start MiniCPM-o 5.5 (default) |
| `scripts/start_speechagent.sh up` | Start or resume 5.5 (`--backend vllm` / `native` for the others) |
| `scripts/start_speechagent.sh rebuild` | Rebuild agent + page; 5.5 engine stays loaded |
| `scripts/rebuild_changed.sh` | Same as `rebuild` |
| `scripts/wipe_speechagent.sh` | Stop speechagent, drain Ada; images and msestream stay |
| `docker compose up -d --build` | Build + start the stack for `COMPOSE_PROFILES` (`gpu-free` clears Ada first) |
| `docker compose run --rm gpu-free` | Stop other Ada users without starting a model |
| `FREE_ADA_GPU=0 docker compose up -d model-server` | Load vLLM without touching msestream |
| `docker compose ps` | Service status |
| `docker compose logs -f agent` | Agent stdout including `SA_TRACE` |
| `docker compose logs -f gpu-stats` | Ada VRAM/util samples + rolling avg/p95/peak/headroom verdicts |
| `docker compose logs -f model-server` | vLLM-Omni / weight download |
| `docker compose logs -f minicpm-worker` | Native PyTorch worker (profile `native`) |
| `scripts/mc55.sh test` / `rehearse` / `voice` / `mode` | MiniCPM-o 5.5 tests and knobs |
| `docker compose logs -f livekit` | SFU / ICE |
| `docker compose restart agent` | Bounce the bot without unloading weights |
| `docker compose up -d --build model-server agent` | Reload after changing `MODEL_NAME` |
| `docker compose down` | Stop **and delete `./logs`** |

## Switch models / backends

`COMPOSE_PROFILES` and `MODEL_BACKEND` must match. **Never set both `vllm` and `native`** — Ada cannot hold both. MiniCPM-o 5.5 is the default launcher backend: `scripts/start_speechagent.sh up`. Do not put 5.5 into `.env`.

vLLM-Omni MiniCPM duplex (default):

```env
MODEL_NAME=openbmb/MiniCPM-o-4_5
MODEL_BACKEND=vllm
COMPOSE_PROFILES=vllm
MODEL_BASE_URL=http://127.0.0.1:8199
```

```bash
docker compose up -d --build model-server agent
```

vLLM-Omni Qwen3-Omni (realtime video stream):

```env
# No small Qwen3-Omni exists; the 30B-A3B MoE only fits the 48 GB Ada as a
# thinker-only 4-bit checkpoint. Qwen2.5-Omni is NOT a realtime-audio option
# (its audio is turn-based blob-only in vLLM-Omni).
MODEL_NAME=cyankiwi/Qwen3-Omni-30B-A3B-Instruct-AWQ-4bit
MODEL_BACKEND=vllm
COMPOSE_PROFILES=vllm
QWEN_SPEAKER=Chelsie
```

OpenBMB native PyTorch duplex (MiniCPM only — no Qwen):

```env
MODEL_NAME=openbmb/MiniCPM-o-4_5
MODEL_BACKEND=native
COMPOSE_PROFILES=native
MODEL_BASE_URL=http://127.0.0.1:22400
```

```bash
docker compose up -d --build minicpm-worker agent
# After worker /health shows model_loaded, smoke the protocol (no LiveKit):
# needs `websockets` on the GPU box (`python3 -m pip install websockets`)
python3 scripts/native_probe.py --wav /path/to/16k_mono.wav --url http://127.0.0.1:22400
```

MiniCPM-o 5.5 (4-bit GGUF, full duplex, tools, up to 9 camera frames a second). Own layer; `.env` is not edited. Full sequence: [MiniCPM-o 5.5](#minicpm-o-55-4-bit-gguf-full-duplex) and [docs/MINICPM55.md](docs/MINICPM55.md).

```bash
scripts/start_speechagent.sh all
# page: https://<MSE_LAN_IP>:6173/patient
scripts/start_speechagent.sh down
```

`VAD_BACKEND=silero` (default) uses LiveKit’s bundled Silero VAD for barge-in / turn edges on every backend. `VAD_BACKEND=energy` is the old RMS hangover detector.

## Voices

**MiniCPM-o 4.5** clones `assets/HT_ref_audio.wav` from the HuggingFace snapshot (auto-downloaded with the weights). Override with `REF_AUDIO_PATH` pointing at a clean **16 kHz mono WAV, 3–10 seconds**.

**Qwen3-Omni-30B-A3B** has built-in speakers: `Chelsie` (female) and `Ethan` (male). Set `QWEN_SPEAKER`. No reference WAV. (The `/v1/video/chat/stream` `session.config` has no speaker field in this build, so `QWEN_SPEAKER` is logged by the agent; `Chelsie` is the model default.)

**MiniCPM-o 5.5** uses the seven SophonV2 recordings (`prentiss`, `topeka`, `eyre`, `lyra`, `clara`, `lawton`, `maddux`) plus the model's bundled voice. `scripts/mc55.sh setup` copies them from msestream and checks hashes; `scripts/mc55.sh voices` builds `prompt_cache.gguf`. Pick a voice on `/patient` or with `scripts/mc55.sh voice NAME`. One voice is loaded at a time.

## How conversation stays real-time

This is a **native omni** path, not ASR → LLM → TTS. vLLM MiniCPM, native MiniCPM, Qwen, and MiniCPM-o 5.5 use different sockets. They cannot share one.

**MiniCPM-o 4.5 via vLLM-Omni** — duplex (`/v1/realtime?duplex=1`):

- Browser camera + mic publish over LiveKit. The agent streams both into MiniCPM-o **while you talk**.
- Mic PCM is appended every **100 ms**. Camera stills (~**1 JPEG/s**, long side 448) ride on those appends as `video_frames` — the OpenBMB duplex contract is one still per ~1 s audio unit.
- `auto_response` is on, so the model can start speaking from the live stream. On VAD stop the agent also sends `input_audio_buffer.commit`.
- Stage-0 `max_model_len` is **8192**. The session also opens with MiniCPM's **basic sliding window** (trim at 3000 tokens, resume at 2000, system/ref-audio prefix kept) so a long call does not hit `context_length_exceeded`.
- Language is locked by the **official English clone prompt** (`AGENT_SYSTEM_PROMPT`), not by `HT_ref_audio.wav`. That WAV is bilingual; without the English prefix MiniCPM falls back to Chinese after a thinker overflow.
- While the model is speaking, silence and camera stills are **not** appended (they were filling the thinker KV and stalling the vocoder). User speech still is, so barge-in works. Stills resume on the next listen unit.
- If a speak stalls (≥4 s with no audio delta), the agent sends `response.cancel` and **reopens the duplex socket** (`duplex.reconnect`). vllm-omni drops `context_length_exceeded` as `dropping error for unknown req` and otherwise leaves a zombie session.
- MiniCPM-o 4.5 **does not self-yield** when you talk over it. The agent runs Silero (or energy) VAD, sends `response.cancel`, and clears the LiveKit queue (client-side barge-in).

**MiniCPM-o 4.5 via OpenBMB native worker** — `/v1/worker/duplex` (no gateway):

- Same LiveKit mic/camera path. The agent buffers PCM into **1 s float32** units (`NATIVE_CHUNK_MS=1000`) and sends `input.append` continuously, including silence. There is **no commit** and **no VAD on the worker** (OpenBMB #17).
- Camera stills stay at **1 JPEG/s**. Higher FPS makes the model babble (OpenBMB #49).
- `session.init` sends both `payload.voice.ref_audio_base64` and legacy `ref_audio_base64`. Token2Wav ref is capped at 10 s.
- Barge-in: Silero `START_OF_SPEECH` while occupying flushes playout **immediately** and sets `force_listen` on the next 1 s unit (model-side listen can lag up to ~1 s). Native has no `response.cancel`. The worker also **cannot self-yield mid-turn** (listen tokens are rewritten to TTS until `current_turn_ended`); after ~10 s of continuous speak, or 2 s of user-level mic while speaking, the agent sends `force_listen`.
- `listen_prob_scale` stays at OpenBMB's **1.0**. Values `<1` make the model ramble and never return the floor.
- Self-imposed **300 s reconnect** (`NATIVE_SESSION_S`) bounds KV growth.
- First-speech latency is the official 1 Hz unit design (~1.5–3 s TTFS). If Grafana `cost_all_ms` median is above 900 ms, enable `torch.compile` on the worker.

Ada checklist (GPU box only — this laptop cannot load the 21 GB worker):

1. `COMPOSE_PROFILES=native docker compose up -d --build` → `curl -sS http://127.0.0.1:22400/health` shows `model_loaded`.
2. `python3 scripts/native_probe.py --wav <16k_mono.wav>` against `:22400` **before** LiveKit. Expect `session.created` then `first_audio_ms`. The probe sends both `payload.voice.ref_audio_base64` and top-level `ref_audio_base64`.
3. Patient UI Connect: Grafana `native.ws_open` → `native.session_created` (no queue events) → `native.append` 1 Hz → `native.first_audio` → `playout.first_frame`.
4. Barge-in: speak over the bot → `vad.start` → playout clears immediately; next `native.listen` may lag up to ~1 s. Speaker echo must not barge in (`vad.echo_hold`).
5. Switch back: `MODEL_BACKEND=vllm` + `COMPOSE_PROFILES=vllm` + `MODEL_BASE_URL=http://127.0.0.1:8199`. vLLM MiniCPM still commits on `END_OF_SPEECH`; Qwen still fires `video.query`. `VAD_BACKEND=energy` still works.
6. Measure `cost_all_ms` in `native.audio_delta`. If median >900 ms, enable `torch.compile` on the worker.

**Qwen3-Omni-30B-A3B** — live video stream (`/v1/video/chat/stream`), not duplex, not one JPEG, not an MP4 at VAD stop. This endpoint is the **Qwen3-Omni** realtime path; Qwen2.5-Omni does not produce streaming audio over it (thinker returns text, talker returns empty codecs). Served from a thinker-only 4-bit MoE checkpoint (`deploy/qwen3_omni.yaml`, all 3 stages on cuda:0):

- Camera ticks become `video.frame` at **5 FPS** as they happen. Mic ticks become `audio.chunk` as they happen. The server keeps a sliding video session (EVS near-duplicate filter, sample `QWEN_VIDEO_NUM_FRAMES` at query time).
- VAD stop (150 ms start / 800 ms stop) sends `video.query`. Speech streams back on `response.output_audio.delta`.
- Wire frames are JPEG because that is vllm-omni's video-stream transport. The session is a video buffer, not a still we chose. The agent never sends `image_url`.

**MiniCPM-o 5.5 via llama.cpp-omni** — `/backend` websocket (no vLLM, no OpenBMB 4.5 worker):

- Same LiveKit mic/camera path. The agent sends **one unit a second** (16 kHz audio plus one picture) whether or not anyone is speaking. Speech comes down at the same time. There is **no turn commit**.
- Camera frames are kept as they arrive. Each second the client packs `MC55_VIDEO_STACK` frames (1, 4, or 9) into the one picture the engine accepts.
- `tools` mode: thinking and tool calls run beside speech. `plain` mode: speech only. Mode and voice are chosen at engine start.
- Barge-in: default `MC55_BARGE=client` flushes LiveKit playout on Silero start, same as the other backends. `MC55_BARGE=model` leaves stopping to the model.
- Grafana: `mc55.engine.ready` → `mc55.session_open` → `mc55.unit` 1 Hz → `mc55.first_audio` → `playout.first_frame`. Verbose llama.cpp output is `models/minicpm55/logs/engine.log`, not Loki.

**All backends:**

- Model speech is **streamed out as it is generated**: each audio delta is decoded immediately, resampled, and clocked into LiveKit at **20 ms**. The agent never waits for a full WAV.
- LiveKit `AudioSource` queue is **120 ms** (shallow) so barge-in is tens of ms, not seconds.
- Browser: AudioContext prewarm on the Connect click, 20 ms inbound playout delay, AEC/NS/AGC, skip Chrome's Linux `"default"` mic.

## GPU pinning

```yaml
environment:
  CUDA_DEVICE_ORDER: PCI_BUS_ID
  CUDA_VISIBLE_DEVICES: "0"   # inside the container the reserved card is cuda:0
deploy:
  resources:
    reservations:
      devices:
        - driver: nvidia
          device_ids: ["1"]    # host nvidia-smi index 1 = Ada 48 GB
          capabilities: [gpu]
```

If `nvidia-smi -L` shows Ada at index 0 on your box, change `ADA_GPU_INDEX` in `.env`. Do **not** set `NVIDIA_VISIBLE_DEVICES` or `CUDA_VISIBLE_DEVICES` to the **host** index after `device_ids` has already selected one card — StageEngineCoreProc children then look for cuda:1, fall back to CPU, and die with `Available KV cache memory: 0.0 GiB`.

MiniCPM-o 4.5 is three colocated stages and needs a **clear 48 GB Ada**. `gpu-free` runs before `model-server` and `docker stop`s other containers pinned to GPU 1 (msestream `interviewer-engine`, `observer-engine`, llama.cpp). Blackwell (`device_ids: ["0"]`, sglang) is not touched. `docker stop` is a manual stop, so MSE `restart: unless-stopped` stays down until you start those engines again. Set `FREE_ADA_GPU=0` to skip.

## Observability

Every meaningful action is one stdout line:

```
SA_TRACE {"ts":..., "agent":"speech", "event":"session.open", "session_id":"lk-default", ...}
```

Promtail parses the prefix, labels `agent` + `event` + `lane`, and stores `session_id` / `trace_id` as structured metadata.

### Event catalog

| Event | When |
|---|---|
| `session.open` / `session.close` | Connect / hangup |
| `session.brain_ready` | Omni engine started |
| `livekit.connect` / `livekit.disconnect` | Bot or user joined/left |
| `track.audio_sub` / `track.video_sub` / `track.audio_pub` | Media tracks |
| `vad.start` / `vad.stop` | Silero or energy VAD edges |
| `vad.silero_start` / `vad.echo_hold` | Silero stream started / barge-in gated while bot audible |
| `turn.barge_in` | User interrupted the agent |
| `duplex.ws_open` / `duplex.session_created` / `duplex.ws_close` | MiniCPM WS |
| `duplex.append` | 1 Hz audio+video heartbeat into the model |
| `duplex.append_speech` | First `is_speech=true` append of an utterance |
| `duplex.video_attach` | JPEG still attached to an audio append (~1 / s) |
| `duplex.commit` | VAD end-of-speech `input_audio_buffer.commit` |
| `duplex.first_audio` | Time-to-first-byte from the model (`latency_ms`) — first delta, not full turn |
| `duplex.audio_delta` | 1 Hz model PCM out (bytes, qsize, rms) |
| `duplex.speak` / `duplex.listen` / `duplex.cancel` | Model turn decision |
| `duplex.rx_stats` | 1 Hz WebSocket event-type histogram |
| `duplex.model_speech_start` / `duplex.model_speech_stop` | Model-side VAD |
| `stream.health` | 1 Hz pipeline snapshot (ready, ring, mic age) |
| `stream.mic_in` / `stream.mic_first` / `stream.mic_gap` | LiveKit mic hop |
| `stream.stall` / `stream.drop_not_ready` | Duplex not producing / WS not ready |
| `native.ws_open` / `native.session_created` / `native.ws_close` | OpenBMB worker duplex |
| `native.append` / `native.video_attach` / `native.first_audio` | 1 s float32 units in, PCM out |
| `native.listen` / `native.speak` / `native.interrupt` / `native.reconnect` | Listen/speak, barge-in, 300 s cap |
| `native.speak_yield` | Client `force_listen` after ramble (`speak_yield`) or loud mic while speaking (`speak_barge`) |
| `qwen.ws_open` / `qwen.ready` / `qwen.ws_close` | Qwen `/v1/video/chat/stream` session |
| `qwen.video_frame` | Live `video.frame` sent into the server buffer |
| `qwen.frames_consumed` | Server sampled this query's frames |
| `qwen.request` / `qwen.first_audio` / `qwen.sse` / `qwen.done` | `video.query` then streamed speech |
| `mc55.session_open` / `mc55.session_closed` / `mc55.session_end` | MiniCPM-o 5.5 llama.cpp-omni session |
| `mc55.unit` | 1 Hz audio+picture unit into the engine (rms, frames, lag) |
| `mc55.first_audio` | Time-to-first-PCM of a turn (`latency_ms` from last user voice) |
| `mc55.turn` | Turn closed (ttfa/ttft/gap/rtf/audio_ms, text clip) |
| `mc55.barge` / `mc55.yielded` / `mc55.yield_timeout` / `mc55.talk_over` / `mc55.cut_in` | Interrupt / yield timing |
| `mc55.think` / `mc55.tool_call` / `mc55.tool_answered` / `mc55.tool_result` / `mc55.tool_error` / `mc55.inject` | Tools-mode thinking and in-memory tools |
| `mc55.chain` / `mc55.you` / `mc55.tool_in` | Finished-call story (`visit`, `row`, `story`); patient words; result reached the model |
| `mc55.filler` / `mc55.leak` | It announced its silent work ("let me check") / said a tool's name or a colleague's role aloud |
| `mc55.look` / `mc55.steer` | `look_closer` enlarged one part of the picture for 4 s / private guidance was injected |
| `mc55.case_start` / `mc55.case_pass` / `mc55.case_fail` / `mc55.test_done` | One of the 49 cases started, passed, or failed, then the set total |
| `mc55.rehearse_start` / `mc55.rehearse_done` | Stand-in run of the cases (no GPU) |
| `vad.bot_cut_in` | 5.5 began in a pause, the patient went on, and we silenced it |
| `mc55.reconnect` / `mc55.open_retry` / `mc55.warning` | Engine drop, camera late, or engine warning |
| `mc55.engine.loading` / `mc55.engine.ready` / `mc55.engine.down` / `mc55.engine.failed` | Supervisor load/VRAM/fail (`agent=mc55-engine`). Verbose llama.cpp-omni output stays in `models/minicpm55/logs/engine.log`, not Loki |
| `error.mc55_event` / `error.mc55_reopen` / `error.mc55_unit` | 5.5 client parse / reopen / unit-loop errors |
| `playout.push` / `playout.first_frame` / `playout.underrun` / `playout.block` / `playout.clear` | Speaker path |
| `video.frame` | JPEG encoded for the active engine (1 fps MiniCPM, 5 fps Qwen) |
| `voice.ref_loaded` | Which WAV / Qwen speaker |
| `error.*` | Failures with traceback |

`TRACE_DEBUG=1` and `STREAM_TRACE=1` (defaults) emit VAD-edge plus 1 Hz pipeline meters (`lane=stream` in Loki). `TRACE_HIRES=1` logs every WebSocket message, audio delta, mic append, playout push, and 10 Hz ring/LiveKit samples. Raw PCM and JPEG are never logged.

On `docker compose down`, `log-janitor` deletes `./logs/**` (Loki chunks + collector files). Docker json-file logs die with the containers. Weights in `./models` are kept.

## Code map

```
speechagent/
  docker-compose.yml          sole runtime
  .env                        keys, model, LAN IP, tuning
  agent/src/
    agent.py                  session: LiveKit + engine + VAD + playout
    duplex_model.py           MiniCPM-o Realtime WebSocket
    qwen_omni.py              Qwen2.5-Omni `/v1/video/chat/stream` + speech out
    token_server.py           POST /api/livekit/token, GET /health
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
    trace.py                  SA_TRACE JSON
    logging_setup.py          LOG_LEVEL, quiet WebRTC loggers
  frontend/                   Vite + React + serve.mjs HTTPS mux (`/patient`)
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
  docs/MINICPM55.md           5.5 bring-up and tests on the Ada
  obs/                        Loki, Promtail, Grafana, janitor
  admin-ui/                   Loki export dashboard (`:3390`)
```

## Ports

| Port | Service |
|---|---|
| 6173 TCP | Capture UI: HTTP 308 → HTTPS `/patient`, plus `/api` and `/rtc` |
| 3300 TCP | Grafana |
| 3310 TCP | Loki |
| 3390 TCP | Admin Loki export dashboard |
| 8860 TCP | Agent token/health (host network) |
| 8880–8882 | LiveKit signaling / TCP media / TURN |
| 51000–51100 UDP | LiveKit WebRTC |
| 8199 TCP | vLLM-Omni (profile `vllm`) |
| 22400 TCP | MiniCPM-o-Demo worker (profile `native`) |
| 22455 TCP | MiniCPM-o 5.5 supervisor `/health` (loopback, profile `minicpm55`) |
| 22456 TCP | MiniCPM-o 5.5 llama.cpp-omni websocket (loopback) |

## Configuration

See [`.env`](.env). Important knobs:

| Variable | Default | Meaning |
|---|---|---|
| `MSE_LAN_IP` | `10.4.7.193` | ICE/TURN advertise this address; TLS cert SAN; capture-ui `:6173/patient`. Must be the GPU box LAN IP, not a laptop. |
| `ADA_GPU_INDEX` | `1` | Host `nvidia-smi` index of the Ada 48 GB |
| `FREE_ADA_GPU` | `1` | Stop other Ada GPU users before vLLM loads |
| `MODEL_NAME` | `openbmb/MiniCPM-o-4_5` | Which omni weights to load |
| `MODEL_BACKEND` | `vllm` | In `.env` this is Qwen/vLLM. The launcher default is MiniCPM-o 5.5 via `minicpm55.env`, not `.env`. `native` = OpenBMB PyTorch worker (MiniCPM 4.5 only). |
| `COMPOSE_PROFILES` | `vllm` | Must match `MODEL_BACKEND`. Never `vllm,native`. `minicpm55` is its own profile. |
| `VAD_BACKEND` | `silero` | `silero` = LiveKit bundled Silero. `energy` = RMS hangover. |
| `NATIVE_CHUNK_MS` | `1000` | Native duplex input unit size (OpenBMB 1 s float32). |
| `NATIVE_SESSION_S` | `300` | Self-imposed native reconnect cap (KV bound). |
| `NATIVE_TTS_REF_MAX_S` | `10` | Token2Wav clone clip cap (OpenBMB #11; 15 s hard-fails). |
| `NATIVE_LISTEN_PROB_SCALE` | `1.0` | OpenBMB listen-head scale. Do not set `<1` (causes endless speak). |
| `NATIVE_SPEAK_YIELD_N` | `10` | Consecutive 1 s speak units before `force_listen` closes the turn. |
| `NATIVE_SPEAK_BARGE_N` | `2` | Consecutive 1 s user-RMS units while speaking before `force_listen`. |
| `HUGGINGFACE_TOKEN` | bashrc | Hub auth for weight download. Read from the GPU-box shell, not `.env` |
| `AUDIO_SOURCE_QUEUE_MS` | `80` | LiveKit speaker queue depth |
| `PLAYOUT_HOLD_S` | `0.25` | Brief silence bridge after real audio drains; longer stalls are treated as idle |
| `PLAYOUT_MAX_WAIT_MS` | `300` | Maximum prebuffer wait for a short delta that cannot reach the 150 ms waterline |
| `BOT_AUDIBLE_GRACE_MS` | `120` | Recent-real-audio window used for barge-in detection |
| `STALL_CANCEL_MS` | `45000` | Last-resort cancellation threshold for a genuinely stuck model response |
| `VAD_STOP_SECS` | `0.80` | Silence before a Qwen turn ends |
| `VIDEO_FPS` | `1` | MiniCPM-o camera cadence (~1 JPEG per 1 s audio unit). Do not raise this for Qwen. |
| `VIDEO_MAX_SIDE` | `448` | MiniCPM JPEG long-side cap so vision tokens fit the sliding window |
| `AGENT_SYSTEM_PROMPT` | English clone prompt | MiniCPM language lock. Official English prefix; do not replace with a generic assistant string. |
| `QWEN_VIDEO_FPS` | `5` | Live `video.frame` rate into Qwen's video-stream session |
| `QWEN_VIDEO_NUM_FRAMES` | `40` | Frames the server samples from the session buffer on `video.query` |
| `QWEN_VIDEO_MAX_FRAMES` | `50` | Server session buffer cap |
| `QWEN_VIDEO_MAX_SIDE` | `448` | Qwen JPEG long-side cap (3B token budget) |
| `TRACE_DEBUG` | `1` | Extra debug traces (VAD edges). Dropped video/audio chunks are not logged. |
| `STREAM_TRACE` | `1` | Realtime pipeline traces (`lane=stream`) for the Grafana **Realtime stream** dashboard |
| `TRACE_HIRES` | `1` | Every packet/frame plus 10 Hz state samples for chopping debug. Grafana: **Audio pipeline debug**. Set `0` for aggregation. |
| `TRACE_ASYNC_WRITE` | `1` | Batch trace writes off the realtime event loop; required for continuous frame-level logging |
| `GPU_STATS_INTERVAL_S` | `2` | `nvidia-smi` sample period (`gpu.sample`) |
| `GPU_STATS_SUMMARY_S` | `30` | Rolling 1m/5m/15m stats line (`gpu.summary`) |
| `GPU_STATS_VERDICT_S` | `300` | Lifetime avg/p95/peak + “would another model fit?” (`gpu.verdict`) |
| `STREAM_TRACE_PERIOD_S` | `1` | Aggregation window for mic/append/delta meters |
| `REF_AUDIO_PATH` | empty | MiniCPM voice clone WAV. Empty uses the snapshot `assets/HT_ref_audio.wav` (required by v0.30.0 duplex). |
| `QWEN_SPEAKER` | `Chelsie` | Qwen built-in voice |
| `ADMIN_PORT` | `3390` | Admin Loki export dashboard. Compose default; no `.env` change required. |
| `LOKI_URL` | `http://loki:3100` | Loki query URL for admin-ui (bridge DNS). Override only if Loki is elsewhere. |

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| Chrome: camera/mic blocked | Use **https://LAN:6173/patient**, accept the self-signed cert. Not `http://`, not GPU `127.0.0.1` from a laptop. |
| Mic: `Could not start audio source` | Chrome Linux `"default"` device. Pick a real input in chrome://settings/content/microphone. |
| Connect hangs / ICE failed | `MSE_LAN_IP` must be the GPU box address the laptop can ping. UDP 51000–51100 + 8882 open on the LAN. |
| `room connection has timed out (signal)` | Browser never reached `wss://<GPU-LAN>:6173/rtc`. Open **https://10.4.7.193:6173/patient** (not the laptop IP). Recreate `livekit` + `frontend` (frontend is host-network so `/rtc` hits `127.0.0.1:8880`). Check Grafana frontend logs for `livekit ws`. |
| Silent agent / `duplex.ws_retry` / `stream.drop_not_ready` | Model never serving. vLLM: Grafana vocoder errors or `0.0 GiB` KV on `:8199`. Native: `minicpm-worker` `/health` must show `model_loaded`; then `native.ws_open` → `native.session_created` → `native.append` → `native.first_audio`. Recreate the profile’s GPU service, then speak. Qwen: `qwen.video_frame` → `qwen.request` → `qwen.first_audio` → `playout.first_frame`. 5.5: `curl -sS http://127.0.0.1:22455/health` must show `"ready": true`; then `mc55.session_open` → `mc55.unit` → `mc55.first_audio`. |
| Qwen `error.qwen` `Query processing failed` / `Stage-1 has no live replica` | v0.30.0 talker dies on the first `video.query` (`prompt_token_ids is None`). The image is patched at start by `/deploy/patch_qwen_talker.py`. Recreate **model-server** (`docker compose --profile vllm up -d --force-recreate model-server`) and confirm Grafana shows `qwen talker patch ...: patched` (not `not found`). A dead stage-1 does not recover in-process. |
| Qwen text (`Hello`) then silence / `codec ids empty after stripping boundary tokens` | **Qwen2.5-Omni over `/v1/video/chat/stream` cannot produce streaming audio** — the talker returns only boundary tokens and code2wav hangs. This is not a config bug; Qwen2.5-Omni audio in vLLM-Omni is turn-based blob-only. Use **Qwen3-Omni** (`MODEL_NAME=cyankiwi/Qwen3-Omni-30B-A3B-Instruct-AWQ-4bit`), which is the model this endpoint is built for. A hung turn still emits `qwen.stall` → `qwen.reconnect` after `QWEN_STALL_S` (12 s). Do not talk while stages load; wait for `qwen.ready`. |
| `model-server` restart loop / port 8199 never listens / `max_num_batched_tokens (32768) is smaller than max_model_len (65536)` | Stage 2 (code2wav) must set `max_model_len: 32768`. The checkpoint default is 65536. Locked in `deploy/qwen3_omni.yaml` with tag **`qwen3-omni-working-2026-10-25`**. |
| Native worker never becomes healthy | HF snapshot not mounted. Need `./models/hf/hub/models--openbmb--MiniCPM-o-4_5/snapshots/<hash>/` (symlinks into `blobs/`). First-boot vLLM download creates this. Check `docker compose logs minicpm-worker`. |
| Native: `Missing Step-Audio2 model files` `config.yaml` / `hift_original.pt` | minicpmo-utils 1.0.7 wants CosyVoice3 vocoder files the HF MiniCPM snapshot does not ship. Rebuild the worker image so it pins **1.0.6** (`docker compose up -d --build minicpm-worker`). |
| `lstat .../MiniCPM-o-Demo/docker: no such file or directory` | Old compose still built from the submodule path. Recreate with this tree (`native-worker/Dockerfile` clones OpenBMB itself). Optional host checkout: `./scripts/ensure-minicpm-demo.sh`. Do not `--no-cache` unless you want to re-download the 6 GB torch wheel. |
| `MiniCPM-o duplex audio output requires ref_audio` / `error.brain` `never sent session.created` | v0.30.0 will not open a duplex session without a clone WAV. Recreate **agent** after this fix so it sends `assets/HT_ref_audio.wav` from `/models/hf`. Override with `REF_AUDIO_PATH`. Model-server does not need a reload. |
| First turns good, then buffering / quiet, then Chinese | Stage-0 `context_length_exceeded` (prompt ~4167 vs old cap 4096). Server logs `dropping error for unknown req`; agent sees `stream.stall` and `ring_ms=0` while `speaking=true`. Recreate **model-server** (8192 cap) **and agent** (sliding window + English clone prompt + reconnect). Grafana: `duplex.session_update` should show `sliding_window=basic`; a hung speak should emit `duplex.stall_cancel` then `duplex.reconnect` within ~4 s. |
| `audio_past_key_values length 1500 exceeds 1500, reset` | Expected MiniCPM audio-encoder window (`max_source_positions=1500`), about every 30 s. Not a crash. Harmless unless it coincides with thinker overflow. |
| `This model does not officially support disabling chunked prefill` | Expected on MiniCPM stage-2 (vocoder yaml sets `enable_chunked_prefill: false`). Ignore. |
| SageMaker `model.py` not found / NVFP4 NaN-clamp skipped | Image noise from the vllm-omni container. Ignore. |
| Qwen `qwen.request skipped=no_frames` | Camera never produced a JPEG. Check `video.frame` and `QWEN_VIDEO_FPS`. Server `video.query` with an empty buffer returns `No frames buffered`. |
| `Available KV cache memory: 0.0 GiB` | GPU not visible in StageEngineCoreProc, or Ada full. Recreate `model-server` after pull. Confirm `runtime: nvidia` and `CUDA_VISIBLE_DEVICES=0`. Free Ada VRAM (`nvidia-smi` on the GPU box). |
| Grafana empty / wrong stack | Open **http://10.4.7.193:3300**, not msestream `:3000`. Filter `{compose_project="speechagent"}`. |
| Need every Loki line as a file | Grafana Explore stops at 5000 lines. Open **http://10.4.7.193:3390** (same host as Grafana `:3300`) and use **Export all Loki logs** (`.ndjson.txt`) or **Export split loki logs** (zip, 9.99 MB parts). Retention is 24h. |
| Ada GPU dashboard empty | Recreate **gpu-stats** (and Grafana if the **Ada GPU** link is missing). `docker compose logs gpu-stats` should show `gpu-stats hello` then a `gpu.summary` line every 30 s. Query-only `nvidia-smi` — it does not take VRAM. |
| Logs still on disk after down | `docker compose logs log-janitor`. The janitor needs 20 s grace. Then `ls logs/`. |
| Ada not used | `nvidia-smi` on the GPU box — compose `device_ids: ["1"]`. Inside the container `CUDA_VISIBLE_DEVICES=0`. |
| 5.5 `engine is not ready: failed` | `tail -50 models/minicpm55/logs/engine.log`. Supervisor events in Grafana: `mc55.engine.loading` / `mc55.engine.ready` / `mc55.engine.failed`. |
| 5.5 out of memory while loading | Another program is on the Ada (`nvidia-smi`), or lower `MC55_CTX` in `minicpm55.env` and `scripts/mc55.sh up` again. Default quant is `Q4_K_M`. |
| 5.5 page says it is loading a voice | Normal: one voice is loaded at a time; a change takes a minute or two. |
| 5.5 "per second" on the page near or above 1000 ms | Engine cannot keep up: set `MC55_VIDEO_DETAIL=low`, then `MC55_VIDEO_STACK=1`, then `scripts/mc55.sh up`. |
| Grafana has no `mc55.*` lines | Agent stdout uses `SA_TRACE`. Engine load/VRAM is `mc55.engine.ready`. Verbose llama.cpp-omni output is **not** in Loki — it is `models/minicpm55/logs/engine.log`. Live visits keep `TRACE_ASYNC_WRITE=1`. |
| the chart shows when you spoke but not your words | `docker logs speechagent-captions-1`; Loki has `mc55.captions_down`. Everything else works without it. |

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
- [docs/MINICPM55.md](docs/MINICPM55.md) — 5.5 bring-up, knobs, and scripted tests on the Ada
- Logging / GPU pin / `/patient` UI patterns from the local `msestream` stack
