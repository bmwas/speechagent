# Logs: what happened, and why

[README](../README.md) · [Experiments](EXPERIMENTS.md) · [MiniCPM-o 5.5](MINICPM55.md) · [Other models](BACKENDS.md) · [Operations](OPERATIONS.md) · **Logs** · [Development](DEVELOPMENT.md)

**Stopping the stack deletes every log.** Loki keeps 24 hours. Download first: `http://<MSE_LAN_IP>:3390`, **Export all Loki logs**, or the split zip with parts of 9.99 MB. **Purge all Loki logs** on that page deletes every line still in Loki; Grafana is then empty. Grafana itself shows at most 5000 lines.

![What runs where](diagrams/architecture.svg)

## Where to look

| You want to know | Open |
|---|---|
| Why did 5.5 call that tool, and what came of it? | The tool chart on the page, or Grafana **Agent traces**, panel "why it called, and what came of it" |
| Did it answer late? | **Realtime stream**, or **Session Lab** on the page (time to first sound, gaps, network) |
| Why was the voice chopped? | **Audio pipeline debug** |
| Is the card full, or too slow? | **Ada GPU**, and "per second" on the page: under 1000 ms |
| Did a container crash? | **Agent logs**, the home page |
| What did the 5.5 engine say while loading? | `models/minicpm55/logs/engine.log`. It is not in Loki |

Grafana is at `http://<MSE_LAN_IP>:3300`, without a login. msestream has its own on `:3000`. Every query needs `{compose_project="speechagent"}` or an `event`.

## The chain behind a tool call

![The chain behind a tool call](diagrams/causal-chain.svg)

One `mc55.chain` line for each finished call. In the "Exact text" of a card on the page you find `visit` and `row`; the line has the same two. The fields and more queries: [MINICPM55.md](MINICPM55.md#the-same-in-loki).

```
{event="mc55.chain"} | json | line_format "{{.name}} [{{.status}}] {{.story}}"
{event="mc55.filler"}                                     it announced its silent work: must stay empty
{event="mc55.leak"}                                       it named a tool or a colleague aloud
{event="mc55.case_fail"}                                  a scripted case failed
{event=~"mc55.(you|think|tool_call|tool_in|turn)"} | json | visit="…"     one visit, step by step
{event="vad.bot_cut_in"}                                  it began in your pause, you went on, we stopped it
{compose_project="speechagent", event=~"error.*"}         all failures
```

A healthy start of 5.5 reads: `mc55.engine.ready`, `mc55.session_open`, `mc55.unit` every second, `mc55.first_audio`, `playout.first_frame`.

## How a line is made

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
| `mc55.unit` | 1 Hz audio+picture unit into the engine (rms, frames, lag; `force_listen`=1 while the patient has the floor in a long story) |
| `mc55.first_audio` | Time-to-first-PCM of a turn (`latency_ms` from last user voice) |
| `mc55.turn` | Turn closed (ttfa/ttft/gap/rtf/audio_ms, text clip) |
| `mc55.barge` / `mc55.yielded` / `mc55.yield_timeout` / `mc55.talk_over` / `mc55.cut_in` | Interrupt / yield timing |
| `mc55.think` / `mc55.tool_call` / `mc55.tool_answered` / `mc55.tool_result` / `mc55.tool_error` / `mc55.inject` | Tools-mode thinking and in-memory tools |
| `mc55.caption` / `mc55.captions_down` | Your words were written down (how long it took) / the captions container did not answer; said once |
| `mc55.chain` / `mc55.you` / `mc55.tool_in` | Finished-call story (`visit`, `row`, `story`); patient words; result reached the model |
| `mc55.filler` / `mc55.leak` | It announced its silent work ("let me check") / said a tool's name or a colleague's role aloud |
| `mc55.unsaid` / `mc55.told` | It was about to tell the patient what it saw, and this was not played (`text`, `note`) / one got through: must stay empty |
| `mc55.doubt` | Such a reply waited `ms` for the patient's last words to be written down |
| `mc55.long_story` | It marked that a longer account begins: 2.5 s of patience from the first word |
| `mc55.recap` / `mc55.memory_drop` | A private summary of the visit went in (`text`, `memory_pct`, `story`=1 while the patient was telling something) / the engine was full and forgot the oldest `seconds` |
| `mc55.sharp_off` | Sharp pictures made the model slow (`last_ms`), so there are no more in this visit |
| `mc55.look` / `mc55.steer` | `look_closer` enlarged one part of the picture for 4 s / private guidance was injected |
| `mc55.case_start` / `mc55.case_pass` / `mc55.case_fail` / `mc55.test_done` | One of the 49 cases started, passed, or failed, then the set total |
| `mc55.scene` / `mc55.scene_cue` / `mc55.scene_done` | Test visit from `/examples`: a scene began / a finding or instruction went in / the tester's verdict beside the chart's |
| `mc55.rehearse_start` / `mc55.rehearse_done` | Stand-in run of the cases (no GPU) |
| `mc55.hold_ignored` | 5.5 spoke in a second in which it was told to listen: the engine was built without `minicpm55/hold.patch` |
| `vad.bot_cut_in` | 5.5 began in a pause, the patient went on, and we silenced it |
| `mc55.reconnect` / `mc55.open_retry` / `mc55.warning` | Engine drop, camera late, or engine warning |
| `mc55.engine.loading` / `mc55.engine.ready` / `mc55.engine.down` / `mc55.engine.failed` | Supervisor load/VRAM/fail (`agent=mc55-engine`). Verbose llama.cpp-omni output stays in `models/minicpm55/logs/engine.log`, not Loki |
| `error.mc55_event` / `error.mc55_reopen` / `error.mc55_unit` | 5.5 client parse / reopen / unit-loop errors |
| `playout.push` / `playout.first_frame` / `playout.underrun` / `playout.block` / `playout.clear` | Speaker path |
| `video.frame` | JPEG encoded for the active engine (1 fps MiniCPM, 5 fps Qwen) |
| `voice.ref_loaded` | Which WAV / Qwen speaker |
| `error.*` | Failures with traceback |

### Debug events

Mostly of use when sound is broken.

| About | Events |
|---|---|
| The export page | `admin.export.loki`, `admin.export.loki.zip`, `admin.purge.loki` |
| audio | `audio.chunk` |
| MiniCPM-o 4.5 on vLLM: socket, turns, messages | `duplex.audio_done`, `duplex.audio_drop`, `duplex.bad_audio_b64`, `duplex.bad_json`, `duplex.binary_frame`, `duplex.commit_skip`, `duplex.committed`, `duplex.context_overflow`, `duplex.dead_session`, `duplex.delta_timing`, `duplex.event`, `duplex.heartbeat`, `duplex.mic_drop`, `duplex.rate_limits`, `duplex.reconnect`, `duplex.reconnect_request`, `duplex.reconnected`, `duplex.response_created`, `duplex.response_done`, `duplex.session_ready`, `duplex.session_update`, `duplex.stall_cancel`, `duplex.text_delta`, `duplex.turn_decision`, `duplex.ws_connected`, `duplex.ws_retry`, `duplex.ws_rx`, `duplex.ws_tx` |
| A failure, with the traceback | `error.audio_loop`, `error.bot_connect`, `error.brain`, `error.duplex`, `error.duplex_cancel`, `error.duplex_reconnect`, `error.duplex_ws`, `error.livekit_down`, `error.model_down`, `error.native_read`, `error.native_reconnect`, `error.playback`, `error.playout_clock`, `error.qwen`, `error.qwen_query`, `error.qwen_reconnect`, `error.qwen_ws`, `error.qwen_ws_connect_failed`, `error.stream_health`, `error.token`, `error.video_loop` |
| The Ada sampler | `gpu.error`, `gpu.hello`, `gpu.sample`, `gpu.summary`, `gpu.verdict` |
| Why the page may not connect yet | `greenroom.hold` |
| Room, people, connection | `livekit.audio_in`, `livekit.capture`, `livekit.participant_join`, `livekit.participant_leave`, `livekit.quality`, `livekit.reconnect`, `livekit.token` |
| MiniCPM-o 4.5 on its own worker | `native.audio_delta`, `native.error`, `native.reconnected`, `native.session_closed`, `native.text`, `native.ws_connected`, `native.ws_retry`, `native.ws_rx` |
| The way to the loudspeaker | `playout.blob_gap`, `playout.buffering`, `playout.capture_timeout`, `playout.clock_slip`, `playout.frame`, `playout.hold_first_blob`, `playout.idle`, `playout.recover`, `playout.resume`, `playout.ring_sample`, `playout.sentence_gap`, `playout.source_active_change`, `playout.stats`, `playout.turn_gap`, `playout.turn_summary` |
| The playout loop asks the model for sound | `pull.chunk`, `pull.empty` |
| Qwen3-Omni: socket, buffer, turns | `qwen.bad_json`, `qwen.buffer`, `qwen.cancel`, `qwen.engine_not_ready`, `qwen.event`, `qwen.heartbeat`, `qwen.model_probe`, `qwen.pending_flush`, `qwen.reconnect`, `qwen.response_start`, `qwen.session_config`, `qwen.session_done`, `qwen.stall`, `qwen.text_delta`, `qwen.text_done`, `qwen.video_tx`, `qwen.ws_connected`, `qwen.ws_retry` |
| Numbers of one finished turn | `session.turn_sample` |
| Hops on the way, once a second | `stream.engine_down`, `stream.livekit_out`, `stream.mic_packet`, `stream.mic_resume`, `stream.playout_pull`, `stream.user_utt_end`, `stream.user_utt_start`, `stream.video_drop` |
| Microphone or camera muted | `track.muted`, `track.unmuted` |
| Speaker queue emptied after an interruption | `turn.source_queue_clear` |
| The voice detector | `vad.energy_assist`, `vad.frame`, `vad.stats` |
| Voice chosen, refused, not valid, or still loading | `voice.accepted`, `voice.conflict`, `voice.validate_fail`, `voice.load` |

## How much is logged

`TRACE_DEBUG=1` and `STREAM_TRACE=1` (defaults) emit VAD-edge plus 1 Hz pipeline meters (`lane=stream` in Loki). `TRACE_HIRES=1` logs every WebSocket message, audio delta, mic append, playout push, and 10 Hz ring/LiveKit samples. Raw PCM and JPEG are never logged.

On `docker compose down`, `log-janitor` deletes `./logs/**` (Loki chunks + collector files). Docker json-file logs die with the containers. Weights in `./models` are kept.

What you say, and what the model says, is in the logs in words (`mc55.you`, `mc55.turn`). Sound and pictures are not.
