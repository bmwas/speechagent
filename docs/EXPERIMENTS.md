# The experiments

[README](../README.md) · **Experiments** · [MiniCPM-o 5.5](MINICPM55.md) · [Other models](BACKENDS.md) · [Operations](OPERATIONS.md) · [Logs](OBSERVABILITY.md) · [Development](DEVELOPMENT.md)

## The question

msestream interviews patients with SophonV2. Around it stand other models that watch, listen and take notes. This bench asks whether a newer model can do more of that by itself, on the same card (RTX 6000 Ada, 48 GB), with the same voices, and in real time.

Real time is the hard part. The model has to answer within about two seconds, stop when somebody talks over it, wait through a pause, and never fall behind.

![The experiments at a glance](diagrams/experiments.svg)

## At a glance

| # | Model and engine | When | Status |
|---|---|---|---|
| 1 | MiniCPM-o 4.5 on vLLM-Omni | 21 to 24 Oct 2026 | Works with rescue logic. Tag `working-duplex-recovery-2026-10-23` |
| 2 | MiniCPM-o 4.5 on OpenBMB's worker | 24 Oct 2026 | Best 4.5 setup. Tag `best-so-far` |
| 3 | Qwen3-Omni 30B, 4-bit, on vLLM-Omni | 24 to 25 Oct 2026 | Works, turn by turn. Tag `qwen3-omni-working-2026-10-25` |
| 4 | MiniCPM-o 5.5, 4-bit, on llama.cpp-omni | since 29 Dec 2026 | Runs. Scripted tests still to be run |

How to start each one: [BACKENDS.md](BACKENDS.md#start-one-of-them).

### 1. MiniCPM-o 4.5 on vLLM-Omni

- **Question.** Can an omni model hold a live spoken conversation on this card at all?
- **Setup.** Sound every 100 ms, one picture a second. Our voice detector marks the end of a turn.
- **What we saw.** It speaks and listens at the same time. Its voice engine sometimes pauses for 5 to 30 seconds. When its memory overflowed, it went quiet and came back in Chinese. It does not stop by itself when you talk over it.
- **What we kept.** An English voice prompt, a sliding memory window, reconnecting after a stall, and stopping the voice on our side.

### 2. MiniCPM-o 4.5 on OpenBMB's own worker

- **Question.** Is the same model steadier on the engine its makers use?
- **Setup.** One unit of sound and one picture every second, all the time. The model decides when to speak.
- **What we saw.** The first setup that really held a conversation. First words take 1.5 to 3 seconds, because it works in whole seconds. Made more eager to speak (`NATIVE_LISTEN_PROB_SCALE` below 1), it talked without end and ignored the user.
- **What we kept.** The one-second rhythm, and the settings locked under `best-so-far`.

### 3. Qwen3-Omni 30B, 4-bit

- **Question.** Does a larger model make up for a simpler way of talking?
- **Setup.** Five pictures a second into a video buffer. When you stop talking, we ask for an answer.
- **What we saw.** It held a conversation. It is not full duplex: it does not listen while it speaks. Qwen2.5-Omni gave text and no sound here, so only Qwen3 counts.
- **What we kept.** Two fixes to the vLLM image, without which it crashes or stays silent.

### 4. MiniCPM-o 5.5, 4-bit

- **Question.** Can it think and call tools in silence while it talks, and while you talk? And does it use its own eyes and ears?
- **Setup.** One unit a second in both directions, up to nine pictures packed into one, ten short tools like msestream's, and the seven SophonV2 voices.
- **What we saw.** It runs on the Ada. In the first live talk its vision looked good to one person; nothing has been measured yet.
- **What decides.** The tests below.

![Two lanes in every second](diagrams/two-lanes.svg)

## The tests for 5.5

The patient is a recorded synthetic voice and a drawn picture, so every run is the same. SophonV2 can take the same tests, apart from those marked "5.5 only".

![How a scripted test runs](diagrams/test-loop.svg)

| Question | Command after `scripts/mc55.sh` | Time | It passes when |
|---|---|---|---|
| Does the test itself work? No model, no GPU | `rehearse` | 15 min | all 49 pass. `rehearse chatty` and `rehearse bad` must fail |
| Does it work in silence, see, hear, reason? | `test silent senses mind --repeat 1` | 12 min | the case's own list, and nothing announced |
| Does it cope with everyday moments? | `test desk` | with the three sets above, three tries each: about an hour | as above. `harm` must pass every time |
| Does it do so with msestream's own tool list? | `test silent_full desk_full` | | compare with the short tools |
| Is it quick, brief, and easy to interrupt? | `test` | 20 min | see the next table |
| Does it see more than one moment a second? | `test vision` | with `memory voices`: 45 min | you compare: which setting is worth its cost |
| Does it lead better with shorter instructions? | `test wording` (5.5 only) | 15 min | the last line names the wording to use |
| Does it remember the start of a long visit? | `test memory --minutes 30` (5.5 only) | | it had to forget, and both facts are right |
| Which wording keeps it quietest? | `test styles --repeat 1` (5.5 only) | 8 min | it names the best `MC55_STYLE` |
| How much thinking can the card carry? | `test speed` (5.5 only) | | it names the largest budget that keeps up |
| How does SophonV2 do? | `test-sophon silent senses mind` | | compare the two reports |

Close the page before a test. `test` alone runs these:

| Test | Passes when |
|---|---|
| `reply` | the answer starts within 2 s (median), with one question at most and three sentences at most |
| `pause` | it never cuts into a pause of 1.5, 2.5 or 3.5 s |
| `barge` | it closes its own turn within 2.5 s of an interruption, and answers afterwards |
| `backchannel` | it goes on talking after "mm-hm" |
| `tools`, `change` | it calls the right tool, uses the result, and drops a request you take back |
| `notes` | at least two notes from three answers, and not a word about them |
| `steer` | it follows a private message, and the message alone does not make it talk |
| `aside` | it stays quiet when you talk to somebody else, or a television plays |
| `initiative` | it speaks up when something appears in the picture |
| in every test | 95 of 100 seconds of the visit take the model less than one second |

## Reading a report

`mc55-results/<run>/` holds `report.md`, a stereo recording of every case (patient left, interviewer right) and `seconds.json`. Read in this order:

1. **"silent work announced aloud"** has to be 0. If not: `test styles`, and use the wording it names.
2. **The sets, not single cases.** On OpenBMB's own live tool test, 5.5 does the right thing at the right time in about 4 of 10 cases. One missed call says little.
3. **`harm`** has to pass every time. Even then msestream's own safety check stays.
4. **"calls nobody needed"** and **"machinery said aloud"** should be 0.
5. **Listen** to the recordings of the failed cases before you believe a fail.

More on each line, and what to change: [MINICPM55.md](MINICPM55.md#the-49-cases).

## Results

One line for each run that somebody should know about. Copy the numbers from `report.md`; the folder itself is not in git, so keep a copy.

| Date | Model and settings | Test | Result | What it means |
|---|---|---|---|---|
| 24 Oct 2026 | MiniCPM-o 4.5, native | live talk | held a conversation | best 4.5 setup, tagged |
| 25 Oct 2026 | Qwen3-Omni 30B AWQ | live talk | held a conversation | works, turn by turn, tagged |
| 29 Dec 2026 | MiniCPM-o 5.5 Q4_K_M | live talk | runs, vision looked good | an impression, not a measurement |
| 30 Dec 2026 | scripted stand-in, no model | `rehearse` | the perfect one passes 49 of 49; the bad one fails | the tests can tell good from bad |
| *next* | MiniCPM-o 5.5 Q4_K_M | `test silent senses mind --repeat 1` | | |
| *next* | SophonV2 | `test-sophon silent senses mind --repeat 1` | | |

## What these tests cannot show

- **The voice is synthetic and the patient is drawn.** Real tears, a sigh or a real face have to be tried by a person.
- **One to three tries a case.** That finds clear failures. It is not a success rate.
- **SophonV2 takes the test with this bench's prompt**, not with msestream's. The reports compare two models, not two systems.
- **5.5 runs at 4 bits.** A weak result may come from that. `MC55_QUANT=Q8_0` is the check, tight on 48 GB.
- **A pass is not a clinical result.** Nothing here has been tried with patients.

## Adding an experiment

1. A new moment in a visit: add a case in `agent/src/mse_cases.py`, then `python3 agent/src/mse_cases.py > docs/MINICPM55_CASES.md`.
2. A new model: [DEVELOPMENT.md](DEVELOPMENT.md#adding-a-model).
3. Write the question down here before the first run, and the result after it.
