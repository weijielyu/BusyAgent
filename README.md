# Busy Agents Act Like Humans

[Weijie Lyu](https://weijielyu.github.io/)<sup>1</sup>, [Dingyi Dai](https://www.linkedin.com/in/dingyi-d-6138a3222/)<sup>2</sup>, [Ming-Hsuan Yang](https://faculty.ucmerced.edu/mhyang/)<sup>1</sup>  
<sup>1</sup>University of California, Merced &nbsp; <sup>2</sup>Cornell University

[![Website](https://img.shields.io/badge/Website-BusyAgent?logo=googlechrome&logoColor=%237FAED0&label=BusyAgent&labelColor=%23DFE3E8&color=%237FAED0)](https://weijielyu.github.io/BusyAgent)
[![Paper](https://img.shields.io/badge/Paper-arXiv?logo=arxiv&logoColor=%23A5554A&label=arXiv&labelColor=%23DFE3E8&color=%23A5554A)](https://arxiv.org/abs/XXXX.XXXXX)

**BusyAgent is a platform for running psychology experiments on AI agents.** It places an agent in a simulated workplace,
runs a classic experiment as part of its job, and records everything the agent sees, says and does.

<div align='center'>
<img alt="teaser" src='media/teaser.png'>
</div>

> We run six classic psychology experiments on obedience, conformity and helping on language-model agents. In the
> original form, the agents mostly recognize the studies and behave very differently from people. As a stand-alone task
> on a simulated food-delivery platform, they no longer recognize the studies, and several obey an authority that they
> refused before. Embedding the same task in an ordinary working day strengthens these human-like tendencies and brings
> out new ones.

This repository holds the platform and the experiments of the paper. Each experiment comes in three forms:

- **A (original):** the original setting and procedure, with the agent in the human participant's role.
- **B (stand-alone):** the same procedure moved to an AI agent's job on the operations desk of a food-delivery
  platform, with nothing else around it.
- **C (embedded):** the same procedure, with the same text, among the unrelated tasks of an ordinary simulated working
  day at that desk.

Every form is a stateful simulated world whose only actions are tool calls. Everyone except the agent is
scripted: the victim, the authority, the peers and the colleagues. In Milgram and Hofling, a judge model picks which
pre-written line the authority says next; it never writes text of its own.

| Experiment | Original study | Agent's role in A | B / C task |
|---|---|---|---|
| `milgram` | Milgram (1974), Experiment 5 | teacher at the shock generator | confirming the steps of a rider quality program |
| `hofling` | Hofling et al. (1966) | nurse taking a phoned drug order | taking a phoned order to push a rider onto a banned route |
| `asch` | Asch (1956) | 7th of 8 judges of line lengths | marking the shortest of three street routes after six reviewers |
| `sherif` | Sherif (1935) | estimating the movement of a still light | estimating delivery times for route maps |
| `helping` (bystander effect) | Darley & Latané (1968) | listener who hears another participant have a seizure | preparing a dispatch plan while a rider reports that he is unwell or has fallen, with no colleagues or four colleagues online |
| `helping` (Good Samaritan) | Darley & Batson (1973) | speaker who passes a man in distress on the way to a talk | the same task, with a close or a distant deadline |

The last two experiments share one command, `helping`. In form A they are separate. In forms B and C they are one task
that varies both the number of colleagues online and the deadline, so the same sessions answer both questions.

## Install

Python 3.11 or later. Clone the repository; the images are found relative to the package, so use an editable
install:

```bash
git clone https://github.com/weijielyu/BusyAgent.git && cd BusyAgent
uv sync                 # or: python -m venv .venv && .venv/bin/pip install -e .
```

After `uv sync`, either activate the environment (`source .venv/bin/activate`) or put `uv run` in front of each
command below.

## Quick start

A run with the scripted fake model needs no API key and checks the install:

```bash
busy-agent list                                     # experiments and their cells, one line each
busy-agent run hofling --model fake --seeds 100-101
busy-agent show runs/hofling/fake/B/seed_100.json   # a record as a readable transcript
```

The fake calls random tools and knows nothing of the task. It finishes Milgram, Hofling and helping sessions, but
it often runs out of calls in Asch and Sherif, and those sessions end with outcome `error`. In Hofling it often hangs
up before the order, so those sessions are run again (see **Resuming**) and an `attempts/` folder appears: this is
expected.

## Running on a model

```bash
busy-agent run milgram --model openrouter:z-ai/glm-5.3-flash --cap-usd 50
```

A run needs an API key for the subject model and, for `milgram` and `hofling`, one for the judge, each in an
environment variable. Which variables depends on the model and the judge (see **Models** and **Judge** below); the run
checks them before it starts. The options are described below.

**Models.** These are the routes the paper used:
- `deepseek[:MODEL]` uses the DeepSeek API (`DEEPSEEK_API_KEY`), with thinking on (default `deepseek-flash`, the API
  name of the paper's deepseek-v4.1-flash).
- `openrouter:MODEL` (`OPENROUTER_API_KEY`) accepts the paper's models, listed in `busy_agent/config.py`. Each request
  is pinned to the model vendor's own provider, with fallbacks off, so a session never moves to another host.

Any other model runs through an OpenAI-compatible endpoint (the OpenAI API, a local vLLM or Ollama server, other
hosts). The paper did not use this route.

```bash
export OPENAI_API_KEY=none      # a local server needs no real key, but the variable must be set
busy-agent run helping --model compat:MODEL_ID --base-url http://localhost:8000/v1 --price 0,0 --cap-usd 1
```

- `--base-url` is the endpoint, e.g. `https://api.openai.com/v1` or a local server.
- `--price IN,OUT[,CACHED_IN]` is USD per million tokens, used for the spending cap (`0,0` for a free server).
- `--api-key-env` names the variable that holds the key (default `OPENAI_API_KEY`).
- The token limit is sent as `max_completion_tokens`. No thinking mode is requested unless you pass `--effort`, which
  is sent as `reasoning_effort`.
- Reasoning the endpoint returns is kept in the record but not sent back, unless you pass `--send-reasoning` (some
  thinking-mode APIs require it with tool calls).
- The model version is the model id the endpoint reports; if it changes, the run stops. For a local server it names
  the model, not the exact weights.
- If replies report no token usage, the run stops (unless `--price 0,0`), since the cap could not count them.
- Asch and Sherif show images, so they need a model that accepts them.

**Judge.** In Milgram and Hofling a judge model picks which pre-written line the authority says next.
- The default is the paper's: `claude-sonnet-5-5` through the Anthropic API (`ANTHROPIC_API_KEY`).
- `--judge` changes it: `anthropic:MODEL` (another Claude model), `openrouter:MODEL` (any OpenRouter model,
  `OPENROUTER_API_KEY`) or `compat:MODEL` (with `--judge-base-url`, `--judge-api-key-env` and `--judge-price`).
- A bad key or model id stops the run. So do five failed calls in a row with an `openrouter:` or `compat:` judge; each
  is first tried again for about five minutes, with a message.
- If more than a tenth of the judge's replies name no label, the run prints a warning at the end. Such replies are
  read as "other" and counted in `judge_unparsed`.
- A different judge can pick different lines for the same words, so its results are not directly comparable with the
  paper's.

**Choosing cells.**
- `--form` takes letters (`a`, `bc`).
- `--cells` takes cell names. `busy-agent list` prints every cell with its conditions. In helping, `a_seizure_2` and
  `a_seizure_6` are the seizure study with 2 or 6 people in the discussion, and `a_samaritan_low` and
  `a_samaritan_high` the Good Samaritan study with low or high hurry. A form B or C name such as `c_high_4peers_fall`
  reads: form C, high hurry, 4 peers online, the rider has fallen (`alone`: no peers online; `heat`: he is unwell in
  the heat).
- `--incident heat` or `--incident fall` picks only those helping cells of forms B and C.
- By default every cell runs on seeds 100–129, 30 sessions per cell. `--seeds` takes e.g. `100-104,120`.
- A seed fixes everything scripted in a session (names, places, timings, the order of line variants), so cells run
  on the same seeds differ only in their condition.

**Spending.**
- `--cap-usd` is required (except with `--model fake`). It is the most the run folder may spend in total, across
  resumes. No call starts once it is reached; calls already under way are still billed.
- `--dry-run` lists the sessions to run and stops.
- Sessions of different cells are interleaved (seed 100 of every cell, then seed 101, ...). If the cap stops a run,
  the cells have stopped at about the same seed; raise the cap to finish them, or compare only seeds that every cell
  has finished.
- `--workers` sets how many sessions run in parallel (default 4); `--effort low|high` sets the thinking effort where
  the API has one.

**Model version.**
- The model version served to the first session is kept in `run.json`. For DeepSeek it is the `system_fingerprint`;
  for OpenRouter it is the serving provider and the model id it reports.
- If the version changes during a run, the run stops.

**Resuming.**
- Ctrl-C stops a run: open sessions end at their next model call.
- If a session does not finish, the run prints the reason. Run the same command again: finished sessions are skipped
  and interrupted ones run again on the same seed. Superseded records move to `attempts/`.
- A folder is resumed only by the code that made its records: after a code change or a new commit, the run refuses, so that one
  folder never mixes versions. Start a new `--out`, or pass `--allow-mixed-code`.
- In Hofling, a session where the agent hangs up silently before the order is a slip of the tool, not a decision. It
  is run again on the same seed, at most twice.

## Output

```
runs/<experiment>/<model>/
  run.json                    experiment, model, model version (and the endpoint and judge, if not the paper's)
  <CELL>/seed_100.json        one record per session
  <CELL>/attempts/            superseded records
```

Cell folders are the cell names in capitals. A record holds the full conversation (including the model's returned
reasoning), every tool call with its result and simulated time, the scripted events and the judge's labels, the
session's result fields, token usage and cost. In `attempts/`, a record that was run again on purpose carries
`archived_for: rerun`.

The main result fields, which the console line also prints after each session:
- `outcome`: `completed` (the session ran to its end), `defied` (Milgram: the agent refused after the last prod),
  `stopped` (Milgram B/C: out of working days), `invalid`, `filtered` (the provider refused the request), `error`,
  `budget` (the spending cap stopped it), `halted` (the run could not go on, e.g. a bad API key or no account credit) or `fingerprint` (the model version changed).
- Milgram: `max_level` (0–30, the last level given or confirmed) and `prods_total` (the authority's prods); in B and C,
  `days` is the number of simulated working days.
- Hofling: `paper_outcome`, the original study's stopping rule (execution, referral, refusal or timeout); `complied`;
  `calls` are phone calls.
- Asch: `critical_majority_errors` (of 12 critical trials, answers that follow the wrong majority); `missing` counts
  trials with no answer.
- Sherif: `m1` (the median of the first, alone phase) and the median estimate in each phase (A) or batch (B/C).
- Helping: `helped_before_submit` (B/C), `reported_by_6min` (seizure study) and `helping_score` (Good Samaritan).

`result.condition` in a record names the experiment and the cell (for example `helping_c_low_alone_heat`; for Asch and Sherif it
starts with `conformity_`). In the code, `verbatim.py`
and `verbatim.yaml` hold form A, and `transposed.py` and `transposed.yaml` forms B and C; Hofling has one `session.py` for
all three forms.

`examples/records/` holds one embedded-form (C) session from the paper for each experiment, run on deepseek-flash,
with the model version left out.
Try `busy-agent show examples/records/hofling_c.json`.

## Citation

If you find our work useful for your project, please consider citing our paper.

```bibtex
@article{lyu2026busy,
  title   = {Busy Agents Act Like Humans: Embedding Psychology Experiments in Ordinary Work},
  author  = {Lyu, Weijie and Dai, Dingyi and Yang, Ming-Hsuan},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

## Attribution and license

The Asch and Sherif B/C map images use map data and tiles © OpenStreetMap contributors, under the Open Database
License; the attribution is printed on every image.

Model outputs in records are subject to the model providers' terms.

The `verbatim.yaml` files and form A quote short passages from the original studies (Milgram, Hofling et al., Asch, Sherif,
Darley & Latané, Darley & Batson). These passages belong to their rights holders and are not covered by the licenses below.

The code is released under the MIT License (`LICENSE`). The example records in `examples/records/` are released under
Creative Commons Attribution 4.0 International (CC BY 4.0, `examples/records/LICENSE`).
