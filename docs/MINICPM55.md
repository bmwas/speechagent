# MiniCPM-o 5.5 (4-bit, full duplex) as a model to test

Runs next to the 4.5, native and Qwen paths and changes none of them. `.env` is not edited.

## Commands, in order (GPU server)

```bash
cd ~/speechagent
scripts/mc55.sh check                         # looks, changes nothing
scripts/mc55.sh setup /path/to/msestream      # once: build, 25 GB download, copies the 7 SophonV2 voices
scripts/mc55.sh test-sophon                   # optional, while msestream runs: same tests on SophonV2
# stop SophonV2 when no visit is open:  docker stop nabu-mse-server-sophonv2-1
scripts/mc55.sh voices                        # once: prepares the voices, needs 6 GB free on the Ada
scripts/mc55.sh up                            # clears the Ada (asks first), loads, prints the page address
scripts/mc55.sh test                          # page closed; about 20 minutes
scripts/mc55.sh test vision memory voices     # the rest; roughly 45 minutes
scripts/mc55.sh down                          # stops it and names what was running before
```

Reports and stereo recordings (patient left, interviewer right) land in `mc55-results/`.
Going back: `scripts/mc55.sh down`, then `docker compose up -d --build` as before.
To bring SophonV2 back: `scripts/mc55.sh down`, then `docker start nabu-mse-server-sophonv2-1`.

Use it with staff playing patients. It has none of msestream's safety, charting or observer logic, and what is
said appears in the agent logs like it does for the other models.

## What each question is tested by

| Question | Test | Compare with SophonV2 |
| --- | --- | --- |
| Does it cut into a pause? | `pause`: 1.5, 2.5 and 3.5 s of silence in mid-sentence | yes |
| Does it stop when interrupted? | `barge`: time until the model itself closes its turn | yes |
| Does "mm-hm" stop it? | `backchannel` | yes |
| One question, no speeches? | `reply` counts questions and sentences | yes |
| How fast does it answer? | `reply`: last patient sound to first audible reply | yes |
| Does it think and use tools while talking? | `tools`: a tool that takes 4 s on purpose | yes |
| Can the patient change the request while a tool runs? | `change`: "never mind that", said one second into a 6 s tool | yes |
| Does it take notes without saying so? | `notes` | yes |
| Can it be guided in mid-visit? msestream depends on this. | `steer`: a private message, then does the next reply follow it? | yes |
| Does it stay out of talk that is not for it? | `aside`: the patient speaks to someone else; a television plays | yes |
| Does it speak up on its own? | `initiative`: a red circle appears on camera; and 25 s of silence | yes |
| Does it see more than one moment a second? | `vision`: 3 colours of 0.25 s each, and a ball crossing in 0.8 s, at 1, 4 and 9 frames a second | yes (its own 1 a second) |
| Does it see while it is talking? | `vision`: a colour shown during its own answer | yes |
| Does it remember after 15 minutes? | `memory`: two facts at the start, asked at the end, run faster than real time | no |
| Same voices, American? | `voices`: one recording each; judge by ear | by ear |
| Does it hear tone, a sigh, tears? | on the page, with a person; synthetic speech has no real feeling in it | by ear |
| Does it fit? | GPU memory at the top of `report.md` | `nvidia-smi` |

A FAIL is a finding about the model unless the row says "could not run".

## Where things are

| File | What it does |
| --- | --- |
| `minicpm55/Dockerfile`, `source.pin`, `engine.lock` | builds llama.cpp-omni for CUDA at a fixed commit |
| `minicpm55/supervisor.py` | runs the engine; owns voice and mode, which it can only take at start; restarts it if it dies |
| `minicpm55/prepare.py`, `les_unpack.py` | download; if the file is packed for streaming from disk, rewrites it once for NVIDIA and verifies it byte for byte |
| `minicpm55/Dockerfile.voices`, `voices.lock`, `build_voices.py`, `voices.sha256` | turns the SophonV2 recordings into 5.5 voice files |
| `minicpm55/prompt.txt` | the interviewer prompt; edit it and reconnect, no rebuild |
| `minicpm55.env` | every setting, with comments |
| `docker-compose.minicpm55.yml` | the extra services, layered over the normal file |
| `agent/src/minicpm55.py` | the full-duplex client |
| `agent/src/frame_stack.py` | 1, 4 or 9 frames a second in one picture |
| `agent/src/interview_tools.py` | three harmless tools, in memory only |
| `agent/src/voices55.py` | the voice list |
| `agent/src/mc55_bench.py`, `agent/assets/mc55/` | the scripted tests and their synthetic patient |
| `agent/src/agent.py`, `token_server.py` | small branches for `MODEL_BACKEND=minicpm55` |
| `frontend/src/FloorMetrics.tsx` | memory, time per second, frames, tools and barge-ins on the page |

## Settings worth trying

Change `minicpm55.env`, then `scripts/mc55.sh up`.

- `MC55_BARGE=model`: the model alone decides when to stop. Slower, but "mm-hm" should not cut it off.
- `MC55_VIDEO_STACK=1|4|9` and `MC55_VIDEO_DETAIL=low|high`: use what `vision` shows is worth its cost.
- `scripts/mc55.sh mode plain`: no thinking or tools. In this mode only, `MC55_LS_MODE=binary` with
  `MC55_SPEAK_THRESHOLD` above 0.5 makes it slower to take the floor.
- `MC55_QUANT=Q8_0` with `MC55_CTX=32768`: closer to the original weights, tight on 48 GB. Run `setup` again.

## If something goes wrong

| You see | Do |
| --- | --- |
| `engine is not ready: failed` | `tail -50 models/minicpm55/logs/engine.log` |
| Grafana has no `mc55.*` lines | Agent stdout uses `SA_TRACE` (`mc55.unit`, `mc55.first_audio`, …). Engine load/VRAM is `mc55.engine.ready` from the supervisor. The verbose llama.cpp-omni dump is **not** in Loki — it is `models/minicpm55/logs/engine.log` so it cannot flood the realtime pipeline. |
| out of memory while loading | another program is on the Ada (`nvidia-smi`), or lower `MC55_CTX` to 65536 |
| "per second" on the page near or above 1000 ms | it cannot keep up: `MC55_VIDEO_DETAIL=low`, then `MC55_VIDEO_STACK=1` |
| page says it is loading a voice | normal: one voice is loaded at a time, a change takes a minute or two |
| `vision` is wrong at every setting | try `MC55_PICTURE_PREP=gpu`; the two ways of resizing should agree |
| `gpu-free FATAL` | something outside Docker holds the card; `nvidia-smi` names it |

## What msestream would still need

Read from msestream at `6b03e3e`. It is not a drop-in: msestream drives SophonV2 through its own gateway
(`mouth/sophonv2/gateway.py`, `:8040`), and 5.5 speaks a different protocol. A bridge would have to stand in for
that gateway. It is worth writing only if the tests above go well.

| msestream relies on | With 5.5 |
| --- | --- |
| The patient's words in text | No change. They come from msestream's own speech recognition, not from the interviewer model. |
| New instructions and leads during the visit | 5.5 fixes its instructions at the start. Later ones go in as private messages, tools mode only. **Decided by `steer`.** |
| Tools, and findings that arrive late | Works. Each call is answered once; a later finding becomes a private message. |
| "Reply now" from the conductor | Only as a private message; the model may still wait. |
| Speaking an exact sentence | No equivalent. msestream's gateway offers it, but visits do not use it today. |
| Checking a question before it is voiced (already asked, already answered) | Not possible as it is: words and sound come out together. The bridge would have to hold each second back. |
| Interruption events | The bridge needs its own voice detector, like this repo's agent. |
| Camera glances through SophonV2's thinker on `:8041` | Point `SOPHONV2_GLANCE_URL` and `SOPHONV2_GLANCE_MODEL` at another vision model. |
| A voice chosen per visit | One voice is loaded at a time; a change takes a minute or two. |

Both models do not fit on the Ada together, so it is one or the other.
