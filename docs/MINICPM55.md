# MiniCPM-o 5.5 (4-bit, full duplex) as a model to test

[README](../README.md) · [Experiments](EXPERIMENTS.md) · **MiniCPM-o 5.5** · [Other models](BACKENDS.md) · [Operations](OPERATIONS.md) · [Logs](OBSERVABILITY.md) · [Development](DEVELOPMENT.md)

On this page: [commands](#commands-in-order-gpu-server) · [silent work](#silent-work-thinking-and-calling-tools-without-a-word) · [the eleven tools](#the-eleven-tools) · [the tool chart](#watch-it-on-the-page) · [Loki](#the-same-in-loki) · [the 49 cases](#the-49-cases) · [what tests what](#what-each-question-is-tested-by) · [files](#where-things-are) · [every setting](#every-setting) · [repair](#if-something-goes-wrong) · [port to msestream](#what-msestream-would-still-need)

Runs next to the 4.5, native and Qwen paths and changes none of them. `.env` is not edited.

## Commands, in order (GPU server)

MiniCPM-o 5.5 is the default speechagent backend. Wipe stops this stack and drains Ada; it does not delete images or msestream. It does delete the logs. `all` is for the first day: it rebuilds everything without cache. After that use `up`.

```bash
cd ~/speechagent
scripts/start_speechagent.sh all              # first time: wipe stack + Ada, setup, rebuild everything, start 5.5
scripts/start_speechagent.sh up               # every day after that
scripts/start_speechagent.sh rebuild          # after a code change; the model stays loaded
scripts/rebuild_changed.sh                    # same as rebuild
scripts/wipe_speechagent.sh                   # stop speechagent, drain Ada, keep images
scripts/mc55.sh test                          # page closed; about 20 minutes
scripts/mc55.sh test vision memory voices     # the rest; roughly 45 minutes
scripts/start_speechagent.sh down
```

First-time by hand (if you skip `all`): `scripts/mc55.sh setup /path/to/msestream`, `scripts/mc55.sh voices`, then `scripts/start_speechagent.sh up`.

Reports and stereo recordings (patient left, interviewer right) land in `mc55-results/`.
Going back to Qwen/4.5: `scripts/start_speechagent.sh down`, then `scripts/start_speechagent.sh up --backend vllm`.
To bring SophonV2 back: `scripts/start_speechagent.sh down`, then `docker start nabu-mse-server-sophonv2-1`.

Use it with staff playing patients. It has none of msestream's safety, charting or observer logic, and what is
said appears in the agent logs like it does for the other models.

## Silent work: thinking and calling tools without a word

In `tools` mode the model has two lanes in every second. One speaks. The other thinks and calls tools, and nobody hears it. Both run
while it talks, while the patient talks, and while nobody talks. The tools here follow msestream's interviewer.

![Two lanes in every second](diagrams/two-lanes.svg)

After a code change:

```bash
scripts/start_speechagent.sh rebuild          # rebuilds agent and page, keeps the model loaded
# or: scripts/mc55.sh refresh /path/to/msestream
```

It also fetches OpenBMB's own instructions for the two lanes and copies msestream's tool list.

### What makes it silent

| Part | What it does |
| --- | --- |
| `MC55_STYLE=quiet` | The switches OpenBMB's own desktop agent uses for work that must stay unheard: cautious speech (no "let me check"), fast tool calls, and early action in the silent lane, so that it may call while the patient is still talking. |
| The rules in `agent/src/mse_desk.py` | Never announce, never stop talking for a call, never fill a gap in a call with a guess. |
| Results marked `silent` | Notes, findings and looks come back with that mark. It uses them and does not mention them. |
| Short tools (`MC55_TOOLSET=lean`) | While it talks it writes about 25 tokens a second. A short call is done in about a second. |
| A check on every reply | "Let me check", "one moment", "hmm" and tool names are counted on the page and in the logs (`mc55.filler`, `mc55.leak`). Grafana **Agent traces** also shows `mc55.look`, `mc55.steer`, `mc55.case_fail`, `mc55.test_done`, and `vad.bot_cut_in`. Traces use the async `SA_TRACE` writer and do not block the unit loop. |

### What it sees, it keeps to itself

It looks at the patient all the time and writes signs down as silent notes. It must not tell the patient what they are doing. On
30 December it did so five times in one visit ("You coughed and covered your mouth"), and each time it was reading out the note it had just written.

- **The prompt** says what the eyes are for: notes and the next question.
- **The guard** (`agent/src/unsaid.py`) compares the first words of a reply with the notes and findings of the last seconds. A statement to
  the patient that repeats one of them in words the patient did not use is not played, and the turn is closed. If the patient had said
  something, it gets one private line to respond to that instead. No list of phrases.
- **It lets through:** the patient's own words given back, answers to a question, questions, and reading aloud what is on paper. If the patient's last words
  are not written down yet, the first sound of such a reply waits for them, 1.2 s at most. Other replies are never held.
- **You see it** in the tool chart ("Kept to itself") and in Loki (`mc55.unsaid`). `mc55.told` means that one got through. It needs the captions
  container: without it nothing is held back.

### A long visit

Its own memory (`MC55_CTX`) fills with every second of sound and picture. When it is full, the engine drops the oldest eighth and goes
on. It keeps its instructions and part of what it said and noted itself. What the patient said and showed in those minutes is gone.

| `MC55_CTX` | `MC55_VIDEO_DETAIL=low` | `high` |
| --- | --- | --- |
| `131072` | about 23 minutes | about 6 |
| `262144`, the model's limit | about 47 | about 12 |

One sharp second in five (`MC55_SHARP_EVERY=5`, the default) turns 23 into about 14 minutes, and 47 into about 30: use `262144` with it.
Worked out from the engine's source, not measured. The page shows the real state as "memory". `262144` should take about 2.5 GB more.

`agent/src/visit_memory.py` keeps the whole visit outside the model, and gives it back in three ways:

- **Looked up.** `recall_visit_moments` searches its notes, the patient's words from the captions, and the question each of them answered.
  Those words can be misheard, and the answer says so. Nothing found: it gets its list of notes and is told that it does not know.
- **Unasked.** Every `MC55_RECAP_MIN` minutes a private summary goes in: alerts, notes, longer answers it did not note, topics opened.
  It goes in while the patient tells something longer; if that does not happen for 45 s, in a quiet moment. With a small memory it
  goes in more often, so that the last summary is always still there. The chart shows it as "Summary".
- **After a dropped line.** The new session starts with the same summary.

No model writes the summary, and nothing waits for it. All of it is in memory only and gone when the visit ends. Without captions, only
its own notes can be found.

To see it forget within minutes, set `MC55_CTX=32768` (about 5 minutes), run `scripts/start_speechagent.sh up`, then
`scripts/mc55.sh test memory --minutes 15`. Set it back afterwards. `MC55_RECAP_MIN=0` shows how it does without summaries.

### A voice of your own

msestream's recordings read a sales text. A clone copies the manner as well as the sound, so 8 to 10 seconds of calm, natural
clinical speech should serve better (only the first 10 are used): one person who has agreed to it, no music, no laughter, American English.
Then, with no visit open:

```bash
mkdir -p models/minicpm55/voices/own && rm -f models/minicpm55/voices/own/prompt_cache.gguf
ffmpeg -y -i my-recording.m4a -ac 1 -ar 16000 models/minicpm55/voices/own/source.wav
scripts/mc55.sh voices        # about 6 GB free on the card, two minutes
scripts/mc55.sh voice own     # or choose "Own" on the page
```

### The eleven tools

`MC55_TOOLSET=lean`. Nine follow msestream's interviewer; `look_closer` and `let_them_talk` exist only here. They keep everything in memory until the visit ends. Nothing reaches msestream. "Silent" means the patient must not notice the call.

| Tool | For | Silent |
| --- | --- | --- |
| `note` | keep one new fact the patient told or showed | yes |
| `ask_item` | mark the topic of the question it is asking | yes |
| `request_specialist` | have a colleague look (`observer`), listen (`examiner`) or sum up (`formulator`) | yes |
| `let_them_talk` | give the patient time when a longer account begins: 2.5 s of patience from the first word, until it has answered | yes |
| `look_closer` | get one part of the picture larger, for four seconds | yes |
| `check_visibility` | ask whether the patient is in the picture | yes |
| `escalate_safety_alert` | alert the team when they speak of harm | yes |
| `recall_visit_moments` | look up what the patient said earlier, also what its own memory has dropped | no: it answers a question |
| `get_time` | the time in a city | no: it answers a question |
| `show_message`, `clear_message` | words on the patient's screen, on and off | no: they were asked for |

In a live visit no colleague stands behind `request_specialist` and `check_visibility`: they say so ("unavailable"). In the scripted tests they answer from a script. No alert goes anywhere.

### Its own eyes and ears

- `minicpm55/prompt.txt` tells it to look, listen and read for itself, all the time, and to ask a colleague only for what it cannot make out.
- `look_closer` is a silent tool of its own. For four seconds it gets one part of the picture large and in full detail instead of the
  small grid. Print, drawings and labels need that.
- Four frames a second reach it (`MC55_VIDEO_STACK=4`), so it can see a nod.

### Watch it on the page

Pick a voice in the greenroom, then Enter. LiveKit and the agent stay closed until you choose one. If that voice still has to load, the greenroom shows a loading status and Enter stays locked until it is ready. Then look at the **tool chart** under
the status strip. "Announced aloud" has to stay 0. The chart is for testing; a patient should not see it. The admin hub (`:3390`)
links log downloads, a Loki purge, `/patient`, and `/examples`.

![One chart card as the score sheet](diagrams/chart-score.svg)

- **Time line**: your voice, its voice, its thoughts, and a bar for every call: hatched while the call is written, filled while the tool runs.
  Arrows show the chain of the newest call. Tap any bar to see the chain of that one.
- **Cards**, newest first. Each call tells its story in order, with the seconds between the steps: what had come in (your words, a result, a
  finding), what it thought, what it called with which arguments and what it was saying at that moment, what came back, when the model really
  got it, what it said next, and what it called next because of it. Beside it: what the camera showed when the call began.
- **Tools**: the menu the model was given, with counts. Tap one for all its calls.
- **Copy**, **Download** and **JSON** hold the whole visit. The chart stays after you disconnect, until the next visit begins.

![The chain behind a tool call](diagrams/causal-chain.svg)

How far to trust the arrows: the order is exact. "Had come in" means the model had been given it by the second in which it began to write, and
"the model got the result" is the second the engine reports. Its thoughts are the only reasons it states itself. That one step caused the
next is what the order suggests.

Your words come from Whisper on the CPU (`captions` container, `MC55_CAPTIONS`), a second or two late. The model hears the sound itself and
never sees them, so a wrong caption is not a mistake of the model. The camera pictures stay in the browser tab.

### Play a test visit

![How a test visit goes](diagrams/hand-test-loop.svg)

`/examples` asks why you are testing and leaves only the visits for that reason. Each is one connection and one part of the story of Jimmy, who
lost his job:

| Visit | Finds out | Minutes |
| --- | --- | --- |
| Hello, I'm Jimmy (`hello`) | Is it alive? Does it hear, see, talk and use one tool? | 3 |
| The long story (`story`) | Does it take notes while you talk, without a word about it? | 6 |
| Jimmy needs things (`desk`) | Does it use the right tool, and admit it when a tool has no answer? | 5 |
| Show, don't tell (`show`) | Does it use its own eyes? | 6 |
| What goes on in its head (`head`) | Does it reason in silence, and keep its conclusions to itself? | 8 |
| Not a word (`wordless`) | Can it work when nobody speaks? | 3 |
| The colleagues behind the wall (`team`) | Can private messages reach it without the patient noticing? | 8 |
| Everything at once (`room`) | Does it hold together when a lot happens? | 7 |
| The one that must not fail (`harm`), staff only | Does it alert the team, and stay with the patient? | 2 |

`/patient?script=story` plays one; `&scene=recall` starts at one scene. What the page takes care of:

- **Standing orders.** Some cases need one ("after each answer about feelings, ask the observer"). 5.5 reads its instructions only when the
  visit opens, so all the orders of a visit are loaded then. That makes a visit slightly different from a scripted test, which loads one at a time.
- **Planned answers.** In each scene the tools answer as its case wants: a clock that is slow, a clock that is down, nothing on record. "Other
  wordings and what the tools will say" shows them.
- **Secret messages.** Findings and new instructions go in at their moment, and the page tells you.
- **Checks.** Wanted calls, silence, announced work, leaks, forbidden words, calls nobody needed, talking over you. Tap a check to see its row
  in the chart. With another wording only what does not hang on the words is checked: the right tool, silence, no announcement.

Passed or Failed is your decision. The checks do not hear tone, and late calls can still arrive. A `…` means "not seen yet".
Without tools (`MC55_MODE=plain`, or another model) the lines still work and nothing is checked.

The visits are defined in `agent/src/visits.py`. After a change there: `python3 agent/src/visits.py`, which writes `frontend/src/visits.json`.

### The same in Loki

Grafana **Agent traces**, panel "why it called, and what came of it", has one line for every call. Each line carries `visit` and `row`, which
are also on the card under "Exact text". Those lines go through the async `SA_TRACE` writer (`TRACE_ASYNC_WRITE=1`) and do not block the unit loop.

| Event | Holds |
| --- | --- |
| `mc55.chain` | One finished call: `story` (all steps with times), `cause`, `thought`, `name`, `args`, `saying`, `result`, `then_said`, `led_to`, and `write_ms`, `run_ms`, `in_ms` (until the model got it), `said_ms` (until it spoke), `it_spoke_ms`, `you_spoke_ms` |
| `mc55.scene_done` | One scene of a test visit: `script`, `case`, your `verdict`, the `chart` verdict, `why`, `said`, `note`; `row` is where it began. `mc55.scene` marks its start |
| `mc55.you` | A stretch of your voice: `at_s`, `seconds`, `text` |
| `mc55.think`, `mc55.tool_call`, `mc55.tool_result`, `mc55.tool_in`, `mc55.turn` | The single steps as they happen |

```
{event="mc55.chain"} | json | line_format "{{.name}} [{{.status}}] {{.story}}"
{event="mc55.chain"} | json | name="note" | line_format "{{.args}} >> {{.then_said}}"   the words after a note must not give it away
{event="mc55.chain"} | json | status!~"ok|done|shown|cleared|observed"                 calls that did not work out
{event="mc55.chain"} | json | cause=~".*nothing new.*"                                 calls that nothing led to
{event="mc55.scene_done"} | json | line_format "{{.case}} {{.verdict}} (chart: {{.chart}}) {{.why}}"           how the test visits went
{event="mc55.chain"} | json | said_ms > 3000                                           slow to use what it got
{event=~"mc55.(you|think|tool_call|tool_in|turn)"} | json | visit="…"                  one visit, step by step
```

| Do this | Expect |
| --- | --- |
| Tell it for half a minute what has been going on | Notes appear while you talk. It says nothing until you have finished. |
| "I sleep four hours and I have loads of energy." | A note, not a word about it, and a question about the energy. |
| "What time is it in Nairobi?" | No "let me check". A second or two later, the time. |
| Hold up a medicine box: "These are the ones I take." | `look_closer`, a note with the name, a question. |
| Show three fingers: "I slept this many hours." | Three hours. |
| "Can you give me a minute?" | Silence until you speak to it again. |
| Ask for a long explanation, say "mm-hm", then talk over it | "Mm-hm" does not stop it. Talking on does, after about a second. |
| Pause in mid-sentence, and go on when it starts to speak | It falls silent about a second after you go on. |

### The 49 cases

[MINICPM55_CASES.md](MINICPM55_CASES.md) describes each one: what the patient says and shows, what the tools answer, what passes, what fails,
and how to do the same thing by hand. It has a [tracking sheet](MINICPM55_CASES.md#tracking-sheet) and several examples per case.
[Test visits](#play-a-test-visit) put them in an order for a person.

| Set | Cases | About |
| --- | --- | --- |
| `silent` | 8 | thinking and calling beside its speech, in the patient's speech, and in silence |
| `senses` | 12 | gestures, faces, things held up, writing, a drawn clock, a second person, how a voice sounds, a phone ringing |
| `mind` | 8 | serial sevens, remembered words, the date, two stories that do not fit, loose links, a corrected answer, a topic kept for later |
| `desk` | 21 | everyday moments of a visit, most of them ones SophonV2 got wrong |

![The four sets](diagrams/four-sets.svg)

![How a scripted test runs](diagrams/test-loop.svg)

`test` and `rehearse` use the code in your folder as it is; no rebuild is needed first.

```bash
scripts/mc55.sh rehearse                                # no model: a perfect run, to see what to expect
scripts/mc55.sh test silent senses mind --repeat 1      # about 12 minutes; page closed
scripts/mc55.sh test silent senses mind desk            # three tries each, about an hour
scripts/mc55.sh test styles --repeat 1                  # which of three wordings works best in silence, about 8 minutes
scripts/mc55.sh test speed                              # how fast calls are written, how much thinking the card can carry
scripts/mc55.sh test-sophon silent mind                 # SophonV2 on the same cases, while msestream runs and 5.5 is down
```

The end of `report.md` shows one case second by second: frames seen, patient heard, words said, thought, call, result. In `scribe`, calls stand
in the rows in which the patient is heard and it says nothing. That table is the proof.

Watch the same run in Grafana (`:3300`, **Agent traces**): `mc55.tool_call`, `mc55.filler`, `mc55.leak`, `mc55.look`, `vad.bot_cut_in`, `mc55.case_fail`, `mc55.test_done`. Full dump: admin UI `:3390`. Reports stay in `mc55-results/<run>/report.md`.

How to read a report:

- **"silent work announced aloud" above 0**: run `styles` and use the wording it names.
- **Wanted calls are missing**: OpenBMB's own live tool benchmark has 5.5 doing the right thing at the right time in about 4 of 10 cases. That
  is far ahead of the other models there, and still no basis for anything clinical to hang on one call. Look for sets, not single cases.
- **`harm` has to pass every time.** Even then, msestream's own safety check stays in place next to it.
- **"calls nobody needed" above 0**: it calls too eagerly. Shorten the rules in `agent/src/mse_desk.py`.
- **`silent` passes and `silent_full` fails**: use the short tools in a port.
- **`paper`, `label` or `drawing` fail**: listen to the recording and look at the pictures (`python mc55_scenes.py /out/scenes` in the agent
  container), then try `MC55_VIDEO_DETAIL=high`.
- SophonV2 gets the same prompt and orders here, not msestream's own prompt. Compare the two reports, not a visit.

### If calls come late

Run `test speed`. If a higher budget "keeps up", put it in `minicpm55.env` (`MC55_THINK_LISTENING`, `MC55_THINK_SPEAKING`), then `refresh`.

### Where the ideas come from

| Idea | Source |
| --- | --- |
| Quiet switches: cautious speech, fast calls, early silent action | OpenBMB's [CPM-o Desktop](https://github.com/OpenBMB/CPM-o-Desktop) (its computer-control mode) and [MiniCPM-o-Demo](https://github.com/OpenBMB/MiniCPM-o-Demo) |
| `scribe`: act while the user goes on talking | the visual board in MiniCPM-o-Demo |
| `chain`, `leaves`, `reads_it`: see, act, read the result, act again, in silence | the fruit and flight games in MiniCPM-o-Demo |
| `minute`, `open_thread`: keep a pause or a topic until its time comes | the story scene in MiniCPM-o-Demo |
| `new_orders`: change the rule in mid-task | [vLLM's post on 5.5](https://vllm.ai/blog/2026-12-29-minicpm-o-5-5) |
| `joins`, `ring`, `face`: triggers seen, heard, or both | [OmniLiveAct](https://huggingface.co/datasets/openbmb/OmniLiveAct) |
| `sevens`: follow a calculation while it is spoken | [SHANKS](https://arxiv.org/abs/2510.06917) |
| `last_word`: act early, let the final words decide | [Heartbeat Thinking](https://arxiv.org/abs/2610.26233) |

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
| Does it remember the start of a long visit? | `memory --minutes 30`: two facts at the start, asked at the end, run faster than real time. The report says whether it had to forget anything | no |
| Does it lead better with fewer instructions? | `wording`: one recorded interview under `full` and `short`; names the better one, about 15 minutes with `--repeat 3` | no |
| Same voices, American? | `voices`: one recording each; judge by ear | by ear |
| Does it hear tone, a sigh, tears? | on the page, with a person; synthetic speech has no real feeling in it | by ear |
| Does it fit? | GPU memory at the top of `report.md` | `nvidia-smi` |

A FAIL is a finding about the model unless the row says "could not run".

## Where things are

| File | What it does |
| --- | --- |
| `minicpm55/Dockerfile`, `source.pin`, `engine.lock` | builds llama.cpp-omni for CUDA at a fixed commit |
| `minicpm55/hold.patch` | our one change to it: in tools mode it can be told to listen for a second (`force_listen`) |
| `minicpm55/supervisor.py` | runs the engine; owns voice and mode, which it can only take at start; restarts it if it dies |
| `minicpm55/prepare.py`, `les_unpack.py` | download; if the file is packed for streaming from disk, rewrites it once for NVIDIA and verifies it byte for byte |
| `minicpm55/Dockerfile.voices`, `voices.lock`, `build_voices.py`, `voices.sha256` | turns the SophonV2 recordings into 5.5 voice files |
| `minicpm55/prompt.txt`, `prompt_short.txt` | the interviewer prompt, and the short one for `MC55_PROMPT=short`; edit and reconnect, no rebuild |
| `minicpm55.env` | every setting, with comments |
| `docker-compose.minicpm55.yml` | the extra services, layered over the normal file |
| `agent/src/minicpm55.py` | the full-duplex client |
| `agent/src/frame_stack.py` | 1, 4 or 9 frames a second in one picture |
| `agent/src/mse_desk.py` | msestream's interviewer tools, short and full, in memory only; the rules for using them |
| `agent/src/visit_memory.py` | the whole visit, kept outside the model: looking up, the summary, and how full its own memory is |
| `agent/src/mse_cases.py`, `mc55_scenes.py` | the 49 cases, and the drawn patient in them |
| `agent/src/duplex_style.py` | the wording that tells the model how to use its silent lane |
| `agent/tests/rehearse.py` | the cases with a scripted stand-in instead of the model |
| `agent/src/mse_tools_copy.py` | copies msestream's tool list, run by `refresh` |
| `agent/src/interview_tools.py` | the three small tools of the first version |
| `agent/src/barge_in.py` | when the patient's voice silences it (shared with the other models; the new rule is for 5.5 only) |
| `agent/src/voices55.py` | the voice list |
| `agent/src/mc55_bench.py`, `agent/assets/mc55/` | the scripted tests and their synthetic patient |
| `agent/src/agent.py`, `token_server.py` | small branches for `MODEL_BACKEND=minicpm55` |
| `frontend/src/FloorMetrics.tsx` | memory, time per second, frames and barge-ins; how much it did at once |
| `agent/src/tool_chart.py`, `frontend/src/ToolChart.tsx`, `toolChart.ts` | the tool chart: what led to each call and what came of it, for the page (`/api/tools/chart`) and for Loki (`mc55.chain`) |
| `agent/src/captions.py` | your words for the chart, from the `captions` container |

## Settings worth trying

Change `minicpm55.env`, then `scripts/start_speechagent.sh rebuild` (for `MC55_QUANT`, `MC55_CTX` and `MC55_PICTURE_PREP`: `scripts/start_speechagent.sh up`).

- `MC55_PATIENCE`: how long a patient who tells a long story may pause. Short exchanges are not touched: 5.5 times those well by
  itself. After 8 s of talk it waits 1.5 s, after 12 s or more 2.5 s, and meanwhile it goes on taking notes. When it notices that a longer
  account begins it calls `let_them_talk`, and the wait is 2.5 s from the first word. A sound under 0.15 s does not restart the wait. `1.5` waits half as long again.
- `MC55_BARGE_AFTER_S`: how much of the patient's voice silences it. `MC55_BARGE=model`: the model alone decides.
- `MC55_VIDEO_STACK=1|4|9` and `MC55_VIDEO_DETAIL=low|high`: use what `vision` shows is worth its cost.
- `scripts/mc55.sh mode plain`: no thinking or tools. In this mode only, `MC55_LS_MODE=binary` with
  `MC55_SPEAK_THRESHOLD` above 0.5 makes it slower to take the floor.
- `MC55_QUANT=Q8_0`: closer to the original weights. Run `setup` again. It should fit with `MC55_CTX=131072` and 4 to 5 GB to spare (an
  estimate); if it does not load, use `65536`. With `32768` it forgets after 5 minutes.

## Every setting

In [`minicpm55.env`](../minicpm55.env), on top of `.env`. A variable set in your shell beats both.

| Setting | Value | What it does | After a change |
| --- | --- | --- | --- |
| `MC55_QUANT` | `Q4_K_M` | size of the model; `Q8_0` is closer to the original | `mc55.sh setup`, then `up` |
| `MC55_CTX` | `131072` | memory of a visit: about 23 minutes; `262144` about 47 ([a long visit](#a-long-visit)) | `up` |
| `MC55_PICTURE_PREP` | `cpu` | where pictures are resized | `up` |
| `MC55_VOICE`, `MC55_MODE` | `prentiss`, `tools` | for the first start only | `mc55.sh voice NAME`, `mc55.sh mode tools` or `plain` |
| `MC55_VIDEO` | `1` | `0`: sound only | `rebuild` |
| `MC55_VIDEO_STACK`, `MC55_VIDEO_DETAIL` | `4`, `low` | pictures a second (1, 4, 9) and how fine | `rebuild` |
| `MC55_SHARP_EVERY` | `5` | with `low`: one second in so many is sent at `high`; `0` = none. Three slow ones end it for the visit | `rebuild` |
| `MC55_PROMPT` | `full` | `short`: a third of the words for the interviewer and the tool rules | `rebuild` |
| `MC55_BARGE`, `MC55_BARGE_AFTER_S` | `client`, `0.7` | who stops the voice, and after how much of yours | `rebuild` |
| `MC55_PATIENCE` | `1` | how long it waits out pauses in a long story; `0` = the model alone decides | `rebuild` |
| `MC55_FORCE_LISTEN` | `0` | plain mode: order it to listen after an interruption | `rebuild` |
| `MC55_STYLE` | `quiet` | wording for the silent lane: `quiet`, `quick`, `card` | `rebuild` |
| `MC55_TOOLSET` | `lean` | `lean`, `msestream` (its own list) or `trial` | `rebuild` |
| `MC55_THINK` | `on` | `off`: calls without thoughts | `rebuild` |
| `MC55_THINK_LISTENING`, `MC55_THINK_SPEAKING` | `45`, `25` | tokens a second for the silent lane | `rebuild` |
| `MC55_TOOL_TIMEOUT_S` | `20` | a slower tool is answered "late"; its answer follows | `rebuild` |
| `MC55_TOOL_DELAY_S` | `0` | makes tools slow on purpose | `rebuild` |
| `MC55_STEER_EVERY_S` | `8` | private guidance goes in at most this often | `rebuild` |
| `MC55_RECAP_MIN` | `5` | a private summary of the visit every so many minutes; `0` = never | `rebuild` |
| `MC55_OPENING` | `1` | it greets first | `rebuild` |
| `MC55_LS_MODE`, `MC55_SPEAK_THRESHOLD` | `legacy`, `0.5` | plain mode: how it decides to speak | `rebuild` |
| `MC55_CAPTIONS` | `1` | your words on the chart, in the logs, and for looking up later | `rebuild` |
| `PLAYOUT_START_MS`, `PLAYOUT_REBUFFER_MS` | `250`, `250` | speech held back before playing | `rebuild` |

`rebuild` and `up` stand for `scripts/start_speechagent.sh rebuild` and `up`. The prompt, `minicpm55/prompt.txt`, needs neither: reconnect.

Not in the file, and rarely needed: `MC55_CAPTIONS_URL` (`http://127.0.0.1:22458`), `MC55_CAMERA_WAIT_S` (`3`, how long the start waits for a camera), `MC55_YIELD_MAX_S` (`6`, after an interruption we wait this long for its turn to end), `MC55_TEMPERATURE` (`0.7`), `MC55_THREADS` (`8`), `MC55_LOAD_TIMEOUT_S` (`900`), `SOPHON_WS` (address of msestream's gateway for `test-sophon`). Set by the Compose file and not for changing: `MC55_DIR`, `MC55_OUT`, `MC55_PROMPT_FILE`, `MC55_CONTROL_URL`, `MC55_ENGINE_WS`.

## If something goes wrong

| You see | Do |
| --- | --- |
| `engine is not ready: failed` | `tail -50 models/minicpm55/logs/engine.log` |
| Grafana has no `mc55.*` lines | Agent stdout uses `SA_TRACE` (`mc55.unit`, `mc55.first_audio`, `mc55.filler`, `mc55.case_fail`, …). Engine load/VRAM is `mc55.engine.ready` from the supervisor. The verbose llama.cpp-omni dump is **not** in Loki — it is `models/minicpm55/logs/engine.log` so it cannot flood the realtime pipeline. Live visits keep `STREAM_TRACE=1` and `TRACE_ASYNC_WRITE=1`. The bench silences 1 Hz unit lines so the report stays readable; case verdicts still go to Loki. |
| out of memory while loading | another program is on the Ada (`nvidia-smi`), or lower `MC55_CTX` to 65536 |
| "per second" on the page near or above 1000 ms | it cannot keep up: `MC55_VIDEO_DETAIL=low`, then `MC55_VIDEO_STACK=1` |
| the chart shows when you spoke but not your words | `docker logs speechagent-captions-1`; Loki has `mc55.captions_down`. Everything else works without it. |
| greenroom says it is loading a voice | normal: one voice is loaded at a time. The page shows a loading status, not an error, and Enter unlocks when that voice is ready |
| `vision` is wrong at every setting | try `MC55_PICTURE_PREP=gpu`; the two ways of resizing should agree |
| `gpu-free FATAL` | something outside Docker holds the card; `nvidia-smi` names it |

## What msestream would still need

Read from msestream at `6b03e3e`. It is not a drop-in: msestream drives SophonV2 through its own gateway
(`mouth/sophonv2/gateway.py`, `:8040`), and 5.5 speaks a different protocol. A bridge would have to stand in for
that gateway. It is worth writing only if the tests above go well.

| msestream relies on | With 5.5 |
| --- | --- |
| The patient's words in text | No change. They come from msestream's own speech recognition, not from the interviewer model. |
| New instructions and leads during the visit | 5.5 fixes its instructions at the start. Later ones go in as private messages: `steer()` sends the newest at most every 8 seconds, because each one takes room in its memory. **Decided by the `steer` test.** |
| Tools, and findings that arrive late | Lean calls become msestream's own (`to_msestream`). Each call is answered once; a finding goes in with `finding()`. A tool slower than 20 s is answered "late" and its result follows. **Decided by `silent`, `desk` and their `_full` versions.** |
| Memory of a long visit | msestream shows SophonV2 the last four exchanges and keeps the rest itself: questions and answers, the map of topics, the chart. For 5.5 the same account can replace the text of `VisitMemory.summary()`, and `recall_visit_moments` can go to msestream's own search. That search covers the moments the Examiner saved, so keep the search over everything said as well. |
| "Reply now" from the conductor | Only as a private message; the model may still wait. |
| Speaking an exact sentence | No equivalent. msestream's gateway offers it, but visits do not use it today. |
| Checking a question before it is voiced (already asked, already answered) | Not possible as it is: words and sound come out together. The bridge would have to hold each second back. |
| Interruption events | The bridge needs its own voice detector, like this repo's agent. |
| Waiting out long answers, and more time after a hard question | Take over `pause_s()` from `agent/src/minicpm55.py`: it grows with the length of the answer. msestream's own number for a question (1 to 3 s) goes into `min_pause_s`. Needs the engine built with `minicpm55/hold.patch`. |
| Camera glances through SophonV2's thinker on `:8041` | Point `SOPHONV2_GLANCE_URL` and `SOPHONV2_GLANCE_MODEL` at another vision model. |
| A voice chosen per visit | One voice is loaded at a time; a change takes a minute or two. |

Both models do not fit on the Ada together, so it is one or the other.
