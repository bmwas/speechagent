# The models and how each one is run

[README](../README.md) · [Experiments](EXPERIMENTS.md) · [MiniCPM-o 5.5](MINICPM55.md) · [Other models](BACKENDS.md) · [Operations](OPERATIONS.md) · [Logs](OBSERVABILITY.md) · [Development](DEVELOPMENT.md)

Four ways to run a speaking, seeing model on one card. What each run was for and what came of it: [EXPERIMENTS.md](EXPERIMENTS.md).

## Start one of them

The launcher starts MiniCPM-o 5.5 unless told otherwise. `--backend` picks which containers start. Which model the agent talks to comes from `.env`, and `.env` names **Qwen3-Omni on vLLM**. For MiniCPM-o 4.5 on vLLM, give the model on the same line:

```bash
scripts/start_speechagent.sh down                             # 5.5 off first; the Ada holds one model

# Qwen3-Omni, as in .env
scripts/start_speechagent.sh up --backend vllm

# MiniCPM-o 4.5 on vLLM-Omni
MODEL_NAME=openbmb/MiniCPM-o-4_5 scripts/start_speechagent.sh up --backend vllm

# MiniCPM-o 4.5 on OpenBMB's own worker
scripts/start_speechagent.sh up --backend native
```

`--backend native` points the agent at the 4.5 worker by itself. Plain `docker compose --profile native up` does not: `.env` still names Qwen. Put `MODEL_NAME` in front of `rebuild` too, or edit `.env` as shown under [Switch models](#switch-models--backends).

| | 4.5, vLLM-Omni | 4.5, native worker | Qwen3-Omni, vLLM-Omni | 5.5, llama.cpp-omni |
|---|---|---|---|---|
| Listens while it speaks | yes | yes | no: it answers when you stop | yes |
| Who ends your turn | our voice detector; the model may start earlier | the model | our voice detector | the model |
| Camera pictures a second | 1 | 1 | 5 | 1, 4 or 9 packed into one |
| Tools and thinking beside speech | no | no | no | yes |
| Stops when you talk over it | our client stops it | our client stops it | our client stops it | our client, after 0.7 s of your voice |
| Restore point (git tag) | `working-duplex-recovery-2026-10-23` | `best-so-far` | `qwen3-omni-working-2026-10-25` | `main` |

## MiniCPM-o 4.5 native: best so far (locked 2026-10-24)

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

Bring it up on Ada: the `native` command [above](#start-one-of-them). Recreate **agent** only when the client changes; recreate **minicpm-worker** only when the pin or `minicpmo-utils` version changes.

## Qwen3-Omni: working (locked 2026-10-25)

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

Bring it up on Ada: `scripts/start_speechagent.sh up --backend vllm`. Recreate **model-server** after any `qwen3_omni.yaml` change; recreate **agent** after client changes.

## MiniCPM-o 5.5 (4-bit GGUF, full duplex)

llama.cpp-omni serving `openbmb/MiniCPM-o-5_5-gguf` on one Ada. True full duplex: one unit a second, both directions. `tools` mode thinks and calls tools beside speech; `plain` mode is speech only. Details and the scripted tests: [MINICPM55.md](MINICPM55.md).

**Stack (Ada)**

- `MODEL_BACKEND=minicpm55` + `COMPOSE_PROFILES=minicpm55` + `MODEL_BASE_URL=http://127.0.0.1:22455`, set by [`minicpm55.env`](../minicpm55.env). Do **not** put these in `.env`.
- Engine: llama.cpp-omni at pin `0f7114f0`, CUDA arch 89, default quant **`Q4_K_M`** (~21 GB file). `Q8_0` is tight on 48 GB.
- Supervisor `:22455` (`/health`, `/config`); engine websocket `:22456/backend`. Both bind loopback only.
- LiveKit is still the only browser/media path. The patient page is the usual `https://<MSE_LAN_IP>:6173/patient`.
- Voices: seven SophonV2 recordings copied from msestream (`prentiss` default). The engine loads **one voice at start**; a change reloads it (a minute or two).
- Camera: the engine takes one picture per second. `MC55_VIDEO_STACK=1|4|9` packs that many frames into the picture. Default stack 4, detail `low`.
- VAD: `VAD_BACKEND=silero`. Default barge-in is client-side (`MC55_BARGE=client`): about a second of the patient's voice over the bot silences it; a short "mm-hm" does not.

**5.5 knobs (in `minicpm55.env`)**

| Knob | Value | Why |
|---|---|---|
| `MC55_QUANT` | `Q4_K_M` | Fits the 48 GB Ada. `Q8_0` needs a new `setup`; it should fit too, with 4 to 5 GB to spare (an estimate). |
| `MC55_CTX` | `131072` | Visit memory in tokens: about 23 minutes with camera at `low` detail, `262144` about 47. Then the oldest eighth is dropped; see [a long visit](MINICPM55.md#a-long-visit). The engine's own `kv` number counts moments, not tokens, and is far too low. |
| `MC55_MODE` | `tools` | Thinking + tools beside speech. `plain` is speech only. |
| `MC55_VOICE` | `prentiss` | First start only. After that the page or `scripts/mc55.sh voice` decides. |
| `MC55_VIDEO_STACK` | `4` | Frames packed into the one picture the engine takes each second. |
| `MC55_VIDEO_DETAIL` | `low` | 64 vision tokens a second in total. `high`: about 320, so the memory fills four times as fast. |
| `MC55_SHARP_EVERY` | `5` | With `low`: one second in five is sent at `high`. `0` = none. |
| `MC55_PROMPT` | `full` | `short` = a third of the words; `test wording` compares them. |
| `MC55_PICTURE_PREP` | `cpu` | Proven resize path. `gpu` is newer. |
| `MC55_BARGE` | `client` | `model` lets the model alone decide when to stop. |
| `MC55_BARGE_AFTER_S` | `0.7` | Seconds of the patient's voice that silence it. |
| `MC55_PATIENCE` | `1` | Long stories only: waits out pauses of up to 2.5 s. `0`: the model alone decides. |
| `MC55_TOOLSET` | `lean` | Nine of msestream's interviewer tools with short calls, and `look_closer`. `msestream` is its own list; `trial` the three small ones. |
| `MC55_STYLE` | `quiet` | Thinks and calls tools without a word about it, also while the patient talks. `quick` and `card` are the alternatives; `scripts/mc55.sh test styles` compares them. |
| `MC55_THINK` | `on` | May think, in silence. `off`: calls only. |
| `MC55_CAPTIONS` | `1` | Writes the patient's words beside the tool calls (page and Loki), with Whisper on the CPU. The model never sees them. |
| `PLAYOUT_START_MS` / `PLAYOUT_REBUFFER_MS` | `250` / `250` | Speech arrives in one-second pieces. |

Full guide, tool chart and settings: [MINICPM55.md](MINICPM55.md). Commands: [OPERATIONS.md](OPERATIONS.md).

## Switch models / backends

`COMPOSE_PROFILES` and `MODEL_BACKEND` must match. **Never set both `vllm` and `native`** — Ada cannot hold both. MiniCPM-o 5.5 is the default launcher backend: `scripts/start_speechagent.sh up`. Do not put 5.5 into `.env`.

vLLM-Omni with MiniCPM-o 4.5 duplex:

```env
MODEL_NAME=openbmb/MiniCPM-o-4_5
MODEL_BACKEND=vllm
COMPOSE_PROFILES=vllm
MODEL_BASE_URL=http://127.0.0.1:8199
```

```bash
docker compose up -d --build model-server agent
```

vLLM-Omni with Qwen3-Omni (realtime video stream). This is what `.env` holds now:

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

`VAD_BACKEND=silero` (default) uses LiveKit’s bundled Silero VAD for barge-in / turn edges on every backend. `VAD_BACKEND=energy` is the old RMS hangover detector.

## Voices

**MiniCPM-o 4.5** clones `assets/HT_ref_audio.wav` from the HuggingFace snapshot (auto-downloaded with the weights). Override with `REF_AUDIO_PATH` pointing at a clean **16 kHz mono WAV, 3–10 seconds**.

**Qwen3-Omni-30B-A3B** has built-in speakers: `Chelsie` (female) and `Ethan` (male). Set `QWEN_SPEAKER`. No reference WAV. (The `/v1/video/chat/stream` `session.config` has no speaker field in this build, so `QWEN_SPEAKER` is logged by the agent; `Chelsie` is the model default.)

**MiniCPM-o 5.5** uses the seven SophonV2 recordings (`prentiss`, `topeka`, `eyre`, `lyra`, `clara`, `lawton`, `maddux`) plus the model's bundled voice. `scripts/mc55.sh setup` copies them from msestream and checks hashes; `scripts/mc55.sh voices` builds `prompt_cache.gguf`. On `/patient`, pick a voice then Enter — the room does not open until then. If that voice is not the one already loaded, the greenroom shows a loading status and Enter stays locked until the engine is ready. Or set the loaded voice with `scripts/mc55.sh voice NAME`. One voice is loaded at a time.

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

1. Start it with the `native` command [above](#start-one-of-them) → `curl -sS http://127.0.0.1:22400/health` shows `model_loaded`.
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
- Barge-in: with the default `MC55_BARGE=client`, 0.7 s of your voice over the bot (`MC55_BARGE_AFTER_S`) flushes LiveKit playout. "Mm-hm" is shorter and does not. The engine then closes the turn within a second. `MC55_BARGE=model` leaves stopping to the model.
- Grafana: `mc55.engine.ready` → `mc55.session_open` → `mc55.unit` 1 Hz → `mc55.first_audio` → `playout.first_frame`. Verbose llama.cpp output is `models/minicpm55/logs/engine.log`, not Loki.

**All backends:**

- Model speech is **streamed out as it is generated**: each audio delta is decoded immediately, resampled, and clocked into LiveKit at **20 ms**. The agent never waits for a full WAV.
- LiveKit `AudioSource` queue is **80 ms** (`AUDIO_SOURCE_QUEUE_MS` in `.env`; shallow) so barge-in is tens of ms, not seconds.
- Browser: AudioContext prewarm on the Connect click, 20 ms inbound playout delay, AEC/NS/AGC, skip Chrome's Linux `"default"` mic.
