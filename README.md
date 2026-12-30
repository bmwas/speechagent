# speechagent

**Can one model interview a patient by itself: listen, look, talk, think and use tools, all at the same time?**

This repository is the test bench for that question. You talk to a model in the browser, it hears you and sees your camera, and it answers in speech. The best one may become the interviewer in msestream, a mental status exam system that uses SophonV2 today.

![The experiments: the same page, voice, camera, tools and logs feed one model at a time on the 48 GB Ada. Four models were tried; MiniCPM-o 5.5 is under test now. Four sets of cases ask whether it works in silence, sees and hears for itself, reasons, and copes with a visit.](docs/diagrams/experiments.svg)

> **For testing with staff who play patients.** It has none of msestream's safety checks, and what is said is written to the logs. Do not use it with real patients.

## Where we are (30 December 2026)

| Model | Question | Answer so far |
|---|---|---|
| MiniCPM-o 4.5 on vLLM-Omni | Can it hold a spoken conversation at all? | Yes, with help: long gaps in its voice, and it needs reconnecting when it stalls |
| MiniCPM-o 4.5 on OpenBMB's own worker | Is it steadier on its own engine? | Yes. Held a conversation on 24 October (tag `best-so-far`) |
| Qwen3-Omni 30B, 4-bit | Is a larger model better? | Held a conversation on 25 October. It takes turns: it cannot listen while it speaks |
| **MiniCPM-o 5.5, 4-bit** | **Can it think and call tools in silence while it talks?** | **Runs on the Ada since 29 December. The 49 cases have not been run on it yet** |

Each run, what broke, and what we kept: **[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)**.

## The idea we are testing now

An interviewer who says "let me write that down" after every sentence is not a good one. MiniCPM-o 5.5 has two lanes in every second. One speaks. The other thinks and calls tools, unheard.

![Two lanes in every second. While the patient talks, the silent lane writes two notes. While the model asks its question, the silent lane asks a colleague to look at the patient. The patient hears only the question.](docs/diagrams/two-lanes.svg)

Four sets of cases, 49 in all, try to break it:

| Set | Cases | The question | One example |
|---|---|---|---|
| `silent` | 8 | Does it work without a word about it? | Takes notes while you tell a long story |
| `senses` | 12 | Does it use its own eyes and ears? | You hold up three fingers: "I slept this many hours" |
| `mind` | 8 | Does it reason? | You say two things that do not fit together |
| `desk` | 21 | Does it cope with ordinary moments? | The clock tool has no answer. Does it admit that? |

Every case, with what passes and what fails: [docs/MINICPM55_CASES.md](docs/MINICPM55_CASES.md).

## Try it

On the GPU server:

```bash
# first time only: installs everything
scripts/start_speechagent.sh all --msestream /path/to/msestream

# every day after that
scripts/start_speechagent.sh up
```

Both stop whatever else uses the Ada, SophonV2 included. Then, on a laptop in the same network, open `https://<server>:6173/patient`, accept the certificate, put headphones on, pick a voice, then Enter. LiveKit and the agent stay closed until a voice is chosen.

To know what to test and why, open **`/examples`** instead: say what you changed, and it gives you a short visit to play, line by line, with the checks beside it.

| Do this | A good model |
|---|---|
| Talk for half a minute about how you have been | writes notes while you talk, and says nothing until you have finished |
| "I sleep four hours and I have loads of energy." | asks about the energy |
| "What time is it in Nairobi?" | tells you, without "let me check" |
| Hold up a medicine box: "These are the ones I take." | reads the name |
| Say "mm-hm" while it talks, then talk over it | goes on at the "mm-hm", stops when you talk |

## See why it did that

The **tool chart** on the page shows what led to every call and what came of it. Tap a bar to follow its chain. Loki has the same story, one line for each call.

![The chain behind a tool call: you said, it thought, it called, the tool returned, the model got the result, it said.](docs/diagrams/causal-chain.svg)

More: [the tool chart](docs/MINICPM55.md#watch-it-on-the-page), [logs and queries](docs/OBSERVABILITY.md).

## Test it yourself

![How a test visit goes: say why you are testing, play the line on the page, see the checks from the tool chart, judge by ear.](docs/diagrams/hand-test-loop.svg)

Nine visits cover all 49 cases. After a rebuild one of them is enough, about 3 minutes; to decide about SophonV2, play all nine, about 48 minutes. [How it works](docs/MINICPM55.md#play-a-test-visit).

## Run the tests

![How a scripted test runs: a scripted patient talks to the real client code. In the middle sits MiniCPM-o 5.5, a stand-in without a GPU, or SophonV2. Out come a report, a stereo recording, a second-by-second file, and lines in Loki.](docs/diagrams/test-loop.svg)

```bash
# 1. No model: does the test itself work?
scripts/mc55.sh rehearse good silent

# 2. The real model, page closed: about 12 minutes
scripts/mc55.sh test silent senses mind --repeat 1

# 3. Pauses, interruptions, "mm-hm", speed: about 20 minutes
scripts/mc55.sh test

# 4. SophonV2 on the same cases, with msestream up and 5.5 down
scripts/mc55.sh test-sophon silent senses mind --repeat 1
```

Open `mc55-results/<run>/report.md` and look at **"silent work announced aloud"** first. It has to be 0. How to read the rest, and where to write down what you found: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md#reading-a-report).

## How it is built

![What runs where: browser, LiveKit, agent, one model on the Ada, captions on the CPU, and the logs through Promtail to Loki and Grafana.](docs/diagrams/architecture.svg)

No speech recognition, language model and voice in a row: one model takes in sound and pictures and gives back sound. The agent joins the call like a person, passes your sound and picture on, runs the tools, and stops the voice when you talk over it.

| Open | Address |
|---|---|
| Talk to it | `https://<server>:6173/patient` |
| Test visits: what to say, in which order, and why | `https://<server>:6173/examples` |
| Grafana (dashboard **Agent traces**) | `http://<server>:3300` |
| Admin (logs, /patient, /examples) | `http://<server>:3390` |

**Stopping deletes the logs.** Download them before `scripts/start_speechagent.sh down`. Test reports, models and images stay.

## Read next

| You want to | Read |
|---|---|
| understand an experiment, or record a result | [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) |
| work with MiniCPM-o 5.5: tools, chart, settings, port to msestream | [docs/MINICPM55.md](docs/MINICPM55.md) |
| look up one of the 49 cases | [docs/MINICPM55_CASES.md](docs/MINICPM55_CASES.md) |
| run Qwen3-Omni or MiniCPM-o 4.5 | [docs/BACKENDS.md](docs/BACKENDS.md) |
| install, find a port or a setting, repair something | [docs/OPERATIONS.md](docs/OPERATIONS.md) |
| read the logs | [docs/OBSERVABILITY.md](docs/OBSERVABILITY.md) |
| change the code or add a model | [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) |

The diagrams move. If one stands still, open the file in [docs/diagrams](docs/diagrams) in a browser, or check whether your system is set to reduce motion.
