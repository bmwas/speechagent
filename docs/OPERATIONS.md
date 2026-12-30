# Install, run, repair

[README](../README.md) · [Experiments](EXPERIMENTS.md) · [MiniCPM-o 5.5](MINICPM55.md) · [Other models](BACKENDS.md) · [Operations](OPERATIONS.md) · [Logs](OBSERVABILITY.md) · [Development](DEVELOPMENT.md)

Run all of this on the GPU server, never on a laptop. The laptop only opens the page.

## Every day

```bash
scripts/start_speechagent.sh up           # start or resume MiniCPM-o 5.5
scripts/start_speechagent.sh rebuild      # after a code change; the model stays loaded (scripts/rebuild_changed.sh is the same)
scripts/start_speechagent.sh status       # engine health and containers
scripts/start_speechagent.sh logs         # engine and agent; full engine log: models/minicpm55/logs/engine.log
scripts/start_speechagent.sh down         # stop. This deletes the logs.
scripts/wipe_speechagent.sh               # stop, and clear the Ada of everything else too
```

| Know this first | |
|---|---|
| **`all` is for the first day** | It wipes the stack, clears the Ada without asking, and rebuilds every image without cache, the 5.5 engine included (15 to 40 minutes). Afterwards use `up`. |
| **Starting 5.5 stops SophonV2** | Everything else on the Ada is stopped first. `up` asks; `all` and `--yes` do not. Back to it: `down`, then `docker start nabu-mse-server-sophonv2-1`. |
| **Stopping deletes the logs** | `down`, `wipe` and `docker compose down` empty `./logs`, Loki's data included. Export first: `http://<MSE_LAN_IP>:3390`. |
| **What stays** | `./models`, `./mc55-results`, images, build cache, and every other project. |
| **Where msestream is** | `--msestream /path/to/msestream` gives the voices and the tool list. Without it the launcher looks in one fixed folder on the lab server. |
| **`mc55.sh test` and `rehearse`** | use the code in your folder as it is. The page and live visits need `rebuild` first. |

## Prerequisites (GPU server)

- Docker Compose v2 + **NVIDIA Container Toolkit**
- CUDA map matching msestream: index `0` = Blackwell, index `1` = **RTX 6000 Ada 48 GB**
- This repo copied onto that box; edit `.env` there
- `HUGGINGFACE_TOKEN` already in the GPU-box `~/.bashrc` — Compose passes it through (do not paste the token into `.env`)
- From a laptop you only open the HTTPS UI

VRAM: MiniCPM-o 4.5 ~12–20 GB on vLLM, ~21.5 GB on the native PyTorch worker; Qwen3-Omni-30B-A3B 4-bit ~18 GB thinker + BF16 talker/code2wav (~0.85 of the card); MiniCPM-o 5.5 Q4_K_M ~21 GB weights plus KV (default `MC55_CTX=131072`). The 48 GB Ada holds one of these, not two.

## Run on the GPU server

First time. Copy from a laptop:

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

# 3. Your own LiveKit key and secret in .env (LIVEKIT_API_KEY, LIVEKIT_API_SECRET)

# 4. Install and start MiniCPM-o 5.5. This stops what else runs on the Ada.
scripts/start_speechagent.sh all --msestream /path/to/msestream

# 5. Look
scripts/start_speechagent.sh status
curl -sS http://127.0.0.1:8860/health
```

Open from a **laptop on the LAN** (not `127.0.0.1` of the GPU box):

- Patient UI: `https://<MSE_LAN_IP>:6173/patient` — Chrome **Advanced → Proceed** (self-signed)
- HTTP on the **same** `:6173` 308s to that HTTPS URL (never to 127.0.0.1, never drops the port)
- LiveKit signaling is same-origin `wss://<MSE_LAN_IP>:6173/rtc`
- Pick a voice, then **Enter**. Allow camera + mic, headphones on, talk. LiveKit stays closed until a voice is chosen. On MiniCPM-o 5.5, a voice change shows a loading status and Enter stays locked until that voice is ready.
- Grafana: `http://<MSE_LAN_IP>:3300` (anonymous Admin). **Not** msestream `:3000`.
  - **Agent logs** (home dashboard) — model-server KV/CUDA errors + per-service stdout
  - **Agent traces** — `SA_TRACE` events (`duplex.*`, `mc55.*`, barge-in, video.frame)
  - **Realtime stream** — duplex (`duplex.video_attach` → `duplex.first_audio`), Qwen (`qwen.video_frame` → `qwen.request` → `qwen.first_audio`), or MiniCPM-o 5.5 (`mc55.session_open` → `mc55.unit` → `mc55.first_audio`) then playout (`lane=stream`)
  - **Ada GPU** — VRAM / util / power over time plus sampler-computed 1m/5m/15m avg, p50, p95, peak, min headroom, duty cycle (`/d/speechagent-gpu`)
- Admin: `http://<MSE_LAN_IP>:3390` — links `/patient`, `/examples`, Grafana, **Export all Loki logs** (`.ndjson.txt`), **Export split loki logs** (zip of `.ndjson.txt` parts, each at most 9.99 MB), and **Purge all Loki logs** (deletes every retained line; Grafana goes empty within a minute or two). 24h lookback. Grafana Explore is capped at 5000 lines; this dump pages past that. Recreate **loki** once so the purge is not held 24h. `docker compose down` still wipes `./logs`.

msestream `/patient` stays at `:5173`. This agent is `:6173`.

Stop with `scripts/start_speechagent.sh down`. It wipes `./logs` and keeps `./models`. Use `down --backend vllm` or `down --backend native` for the other models.

## What Compose does

On the GPU server, **`scripts/start_speechagent.sh all` is the entire install** for MiniCPM-o 5.5 (default). The other models: [BACKENDS.md](BACKENDS.md#start-one-of-them). You do not install Python, Node, vLLM, LiveKit, or model weights on the host. See [MINICPM55.md](MINICPM55.md).

That one command:

1. Builds `agent` (Python 3.11 + LiveKit SDK) inside Docker
2. Builds `frontend` (`npm ci` + Vite + `serve.mjs` HTTPS mux on :6173) and mints a self-signed TLS cert (SAN includes `MSE_LAN_IP`)
3. Builds the 5.5 engine (llama.cpp-omni for CUDA), or pulls `vllm/vllm-omni:v0.30.0` (flash-attn included) for the vLLM models; pulls LiveKit, Loki, Promtail, Grafana
4. Pins the model to the Ada GPU (`ADA_GPU_INDEX`, default host index **1**)
5. Downloads HuggingFace weights into `./models` (kept across `down`)
6. Starts LiveKit on host network so ICE/TURN advertise `MSE_LAN_IP`
7. Starts Promtail → Loki → Grafana → admin-ui (`:3390`); `log-collector` copies stdout into `./logs`
8. On `docker compose down`, `log-janitor` **deletes `./logs`** (weights stay)

Do **not** run Compose on a laptop or any host without the Ada GPU.

## Services

msestream keeps `:5173` / `:7860` / `:7880` / `:3000` / `:3100`. This stack uses the offsets above so both can listen at once. They still **share Ada GPU 1** — two omni models can OOM.

| Service | Role |
|---|---|
| `livekit` | Self-hosted SFU. Host network so ICE/TURN advertise the GPU LAN IP. |
| `model-server` | `vllm/vllm-omni:v0.30.0` (prebuilt, includes flash-attn). Pinned to Ada GPU. Profile **`vllm`**. |
| `minicpm-worker` | OpenBMB MiniCPM-o-Demo PyTorch worker (`/v1/worker/duplex`). Profile **`native`**. Not started with vLLM. |
| `minicpm55-engine` | llama.cpp-omni + supervisor for MiniCPM-o 5.5 GGUF. Profile **`minicpm55`**, started by `scripts/start_speechagent.sh`. Not started with vLLM or native. |
| `captions` | Whisper on the CPU, 5.5 only. Writes your words for the tool chart and the logs. The model never sees them. `MC55_CAPTIONS=0` leaves it out. |
| `minicpm55-prepare` / `minicpm55-voices` | One-shot jobs of `mc55.sh setup` and `mc55.sh voices`: download the weights, prepare the voices. |
| `gpu-free` | One-shot: stops whatever else uses the Ada before a model loads. `FREE_ADA_GPU=0` skips it. |
| `agent` | Joins the room as a bot, streams A/V into the model, publishes speech back. |
| `frontend` | Same capture-ui mux as msestream, on **:6173** host network, SPA at `/patient`, proxies `/api` and `/rtc` to loopback. |
| `loki` / `promtail` / `grafana` | Log pipeline. Anonymous Grafana Admin. |
| `admin-ui` | Download all Loki logs as `.ndjson.txt` (and a 9.99 MB-split zip), or purge every Loki line. Anonymous on `:3390`. |
| `gpu-stats` | Host `nvidia-smi` sampler (query only, no VRAM). `SA_TRACE gpu.sample` / `gpu.summary` / `gpu.verdict` → Grafana **Ada GPU**. |
| `log-collector` | Copies container stdout into `./logs/*.log`. |
| `log-janitor` | On `compose down` (SIGTERM), deletes everything under `./logs/`. |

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
| 22458 TCP | Captions, Whisper (loopback, 5.5) |

## Compose commands (GPU server only)

| Command | What it does |
|---|---|
| `scripts/start_speechagent.sh all` | First install: wipe this stack + Ada, rebuild all without cache, start MiniCPM-o 5.5 |
| `scripts/start_speechagent.sh up` | Start or resume 5.5 (others: [BACKENDS.md](BACKENDS.md#start-one-of-them)) |
| `scripts/start_speechagent.sh rebuild` | Rebuild agent + page; 5.5 engine stays loaded |
| `scripts/rebuild_changed.sh` | Same as `rebuild` |
| `scripts/wipe_speechagent.sh` | Stop speechagent, drain Ada; images and msestream stay |
| `docker compose up -d --build` | Build + start what `.env` names, which is Qwen3-Omni, not 5.5 (`gpu-free` clears Ada first) |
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
| `scripts/diag-remote.sh` | Print containers, images and last logs in one go, to paste into a bug report. Read it first; it holds log lines |
| `scripts/ensure-minicpm-demo.sh` | Fetch OpenBMB's 4.5 worker sources at the pinned commit |
| `scripts/free-ada.sh` | What `gpu-free` runs. Not meant to be called by hand |
| `scripts/validate_voices.py` | Check the 4.5 voice recordings in the repo against their list |

### `scripts/mc55.sh`, the 5.5 helper

| Command | What it does |
|---|---|
| `scripts/mc55.sh check` | Look at the card, the disk and Docker. Changes nothing |
| `scripts/mc55.sh setup /path/to/msestream` | Once: build, download 25 GB, copy the voices and the tool list |
| `scripts/mc55.sh voices` | Once: prepare the voices. Needs 6 GB free on the Ada |
| `scripts/mc55.sh voice NAME` / `scripts/mc55.sh mode tools` or `plain` | Change the voice / switch thinking and tools on or off. The model reloads |
| `scripts/mc55.sh test` / `test-sophon` / `rehearse` | The scripted tests: [EXPERIMENTS.md](EXPERIMENTS.md#the-tests-for-55) |
| `scripts/mc55.sh up` / `refresh` / `down` | What the launcher calls for `up`, `rebuild` and `down` |
| `scripts/mc55.sh status` / `scripts/mc55.sh logs` | Engine health and containers / last lines of engine and agent |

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

## Configuration

[`.env`](../.env) is read first, [`minicpm55.env`](../minicpm55.env) on top of it when 5.5 runs. A variable set in your shell beats both. The 5.5 settings are in [MINICPM55.md](MINICPM55.md#every-setting). The value column shows what the repo has now.

| Variable | Value | Meaning |
|---|---|---|
| `MSE_LAN_IP` | your server | ICE/TURN advertise this address; TLS cert SAN; capture-ui `:6173/patient`. Must be the GPU box LAN IP, not a laptop. |
| `ADA_GPU_INDEX` | `1` | Host `nvidia-smi` index of the Ada 48 GB |
| `FREE_ADA_GPU` | `1` | Stop other Ada GPU users before vLLM loads |
| `MODEL_NAME` | `cyankiwi/Qwen3-Omni-30B-A3B-Instruct-AWQ-4bit` | Which omni weights to load |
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
| `PLAYOUT_HOLD_S` | `0.40` | Brief silence bridge after real audio drains; longer stalls are treated as idle |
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
| `TRACE_HIRES` | `0` | `1` adds every packet/frame plus 10 Hz state samples, to find chopped sound. Grafana: **Audio pipeline debug**. A five-minute visit is then over 60 MB of logs. |
| `TRACE_ASYNC_WRITE` | `1` | Batch trace writes off the realtime event loop; required for continuous frame-level logging |
| `GPU_STATS_INTERVAL_S` | `2` | `nvidia-smi` sample period (`gpu.sample`) |
| `GPU_STATS_SUMMARY_S` | `30` | Rolling 1m/5m/15m stats line (`gpu.summary`) |
| `GPU_STATS_VERDICT_S` | `300` | Lifetime avg/p95/peak + “would another model fit?” (`gpu.verdict`) |
| `STREAM_TRACE_PERIOD_S` | `1` | Aggregation window for mic/append/delta meters |
| `REF_AUDIO_PATH` | empty | MiniCPM voice clone WAV. Empty uses the snapshot `assets/HT_ref_audio.wav` (required by v0.30.0 duplex). |
| `QWEN_SPEAKER` | `Chelsie` | Qwen built-in voice |
| `ADMIN_PORT` | `3390` | Admin Loki export dashboard. Compose default; no `.env` change required. |
| `LIVEKIT_API_KEY` / `LIVEKIT_API_SECRET` | set your own | Sign the room tokens. Needed; Compose stops without them |
| `LOKI_URL` | `http://loki:3100` | Loki query URL for admin-ui (bridge DNS). Override only if Loki is elsewhere. |

### Less common

| Variable | Value | Meaning |
|---|---|---|
| `LIVEKIT_URL` / `LIVEKIT_PUBLIC_URL` | `ws://127.0.0.1:8880` / empty | Where the agent finds LiveKit / what the browser is told. Empty: the page's own address |
| `LIVEKIT_PORT`, `LIVEKIT_TCP_PORT`, `LIVEKIT_TURN_PORT` | `8880`, `8881`, `8882` | LiveKit ports |
| `LIVEKIT_RTC_PORT_START` / `LIVEKIT_RTC_PORT_END` | `51000` / `51100` | UDP range for sound and picture |
| `LIVEKIT_NODE_IP` | as `MSE_LAN_IP` | Address LiveKit advertises |
| `FRONTEND_PORT`, `AGENT_PORT`, `GRAFANA_PORT`, `LOKI_PORT`, `MODEL_PORT` | `6173`, `8860`, `3300`, `3310`, `8199` | Ports of the page, agent, Grafana, Loki, vLLM |
| `COMPOSE_PROJECT_NAME` | `speechagent` | Name in front of every container. Promtail filters on it |
| `GPU_MEMORY_UTILIZATION` / `MAX_MODEL_LEN` | `0.85` / `2048` | vLLM, only when a model has no file in `model-server/deploy/` |
| `MINICPM_VAD_STOP_SECS` | `1.2` | Silence before a MiniCPM turn is committed. `VAD_STOP_SECS` is for Qwen |
| `VAD_MIN_VOLUME` / `VAD_CONFIDENCE` | `0.01` / `0.5` | Quieter sound is ignored / how sure Silero must be |
| `VAD_INTERRUPT_MIN_S` / `VAD_HOLD_NEEDS_VOICE` | `0.50` / `0` | Voice over the bot before it is cut. 5.5 sets them to `MC55_BARGE_AFTER_S` and `1` |
| `AUDIO_CHUNK_MS` | `100` | Size of the microphone pieces sent to vLLM |
| `PLAYOUT_START_MS` / `PLAYOUT_REBUFFER_MS` | `150` / `150` | Speech held back before playing. 5.5: `250` / `250` |
| `PLAYOUT_FIRST_BLOB_WAIT_MS` / `PLAYOUT_FIRST_BLOB_MIN_MS` | `2500` / `400` | Holds Qwen's short first piece until more arrives |
| `PLAYOUT_CAPTURE_TIMEOUT_S` / `LEADING_SILENCE_RMS` | `0.08` / `80` | Give up on a stuck speaker write / what counts as silence at the start |
| `DUPLEX_DECISION_TIMEOUT_MS` | `8000` | 4.5 on vLLM: no decision after a commit for this long, reconnect |
| `MINICPM_LISTEN_COMMIT_FLUSH_S` | `0.20` | 4.5 on vLLM: wait before speech left over from a declined turn is committed |
| `NATIVE_LISTEN_LOCK_RMS`, `NATIVE_SPEAK_BARGE_RMS`, `NATIVE_TTS_REF_MIN_S` | `400`, `400`, `5` | 4.5 native: loudness that counts as you / shortest voice clip in seconds |
| `TRACE_QUEUE_MAX`, `TRACE_BATCH_MAX`, `TRACE_FLUSH_MS` | `20000`, `256`, `20` | The background log writer |
| `SA_TRACE_DISABLED` | empty | `1` turns every `SA_TRACE` line off |
| `LOKI_EXPORT_QUERY` | empty | Another query for the export page |

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| A 4.5 or Qwen start, and nobody answers | `.env` still names the other model. See [BACKENDS.md](BACKENDS.md#start-one-of-them). |
| `cannot import name …` in a test after `git pull` | The scripts now mount your folder; pull again. For the page: `scripts/start_speechagent.sh rebuild`. |
| Chrome: camera/mic blocked | Use **https://LAN:6173/patient**, accept the self-signed cert. Not `http://`, not GPU `127.0.0.1` from a laptop. |
| Mic: `Could not start audio source` | Chrome Linux `"default"` device. Pick a real input in chrome://settings/content/microphone. |
| Connect hangs / ICE failed | `MSE_LAN_IP` must be the GPU box address the laptop can ping. UDP 51000–51100 + 8882 open on the LAN. |
| `room connection has timed out (signal)` | Browser never reached `wss://<GPU-LAN>:6173/rtc`. Open **https://<MSE_LAN_IP>:6173/patient** (not the laptop IP). Recreate `livekit` + `frontend` (frontend is host-network so `/rtc` hits `127.0.0.1:8880`). Check Grafana frontend logs for `livekit ws`. |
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
| Grafana empty / wrong stack | Open **http://<MSE_LAN_IP>:3300**, not msestream `:3000`. Filter `{compose_project="speechagent"}`. |
| Need every Loki line as a file | Grafana Explore stops at 5000 lines. Open **http://<MSE_LAN_IP>:3390** (same host as Grafana `:3300`) and use **Export all Loki logs** (`.ndjson.txt`) or **Export split loki logs** (zip, 9.99 MB parts). Retention is 24h. **Purge all Loki logs** on that page deletes every line still in Loki. Recreate **loki** once after this change, or a purge waits a day. |
| Ada GPU dashboard empty | Recreate **gpu-stats** (and Grafana if the **Ada GPU** link is missing). `docker compose logs gpu-stats` should show `gpu-stats hello` then a `gpu.summary` line every 30 s. Query-only `nvidia-smi` — it does not take VRAM. |
| Logs still on disk after down | `docker compose logs log-janitor`. The janitor needs 20 s grace. Then `ls logs/`. |
| Ada not used | `nvidia-smi` on the GPU box — compose `device_ids: ["1"]`. Inside the container `CUDA_VISIBLE_DEVICES=0`. |
| 5.5 `engine is not ready: failed` | `tail -50 models/minicpm55/logs/engine.log`. Supervisor events in Grafana: `mc55.engine.loading` / `mc55.engine.ready` / `mc55.engine.failed`. |
| 5.5 out of memory while loading | Another program is on the Ada (`nvidia-smi`), or lower `MC55_CTX` in `minicpm55.env` and `scripts/start_speechagent.sh up` again. Default quant is `Q4_K_M`. |
| 5.5 page says it is loading a voice | Normal: one voice is loaded at a time; a change takes a minute or two. |
| 5.5 "per second" on the page near or above 1000 ms | Engine cannot keep up: set `MC55_VIDEO_DETAIL=low`, then `MC55_VIDEO_STACK=1`, then `scripts/start_speechagent.sh rebuild`. |
| Grafana has no `mc55.*` lines | Agent stdout uses `SA_TRACE`. Engine load/VRAM is `mc55.engine.ready`. Verbose llama.cpp-omni output is **not** in Loki — it is `models/minicpm55/logs/engine.log`. Live visits keep `TRACE_ASYNC_WRITE=1`. |
| the chart shows when you spoke but not your words | `docker logs speechagent-captions-1`; Loki has `mc55.captions_down`. Everything else works without it. |
