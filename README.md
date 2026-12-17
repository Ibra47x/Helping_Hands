# Helping_Hands

Open models on your own GPU that take the routine work off Claude's plate, and get better at it every time Claude
corrects them.

<p align="center"><img src="docs/media/router.gif" width="100%" alt="A summarize job starts on Qwen3.5-9B because 9 of its last 10 runs passed. It passes its checks in 4.8 seconds, then the model unloads."></p>

Claude Code stays in charge. It hands checkable, token-heavy jobs (summarize call notes, pull rows out of a CSV,
name a pile of files, condense a test log) to a local model, checks every answer before anyone uses it, and turns
each correction into a rule, a worked example and a test case. A router sends each kind of job to the cheapest model
that has proven it can do it, and the models are off whenever nothing is running.

One Python file, one helper file, standard library only. No packages to install, no service, no telemetry.

## How a job flows

```
Claude Code ──► local.py run --job summarize --in notes.md
                  │
                  ├─ router: which model has earned "summarize"?   (9 of its last 10 runs passed)
                  │     Qwen3.5-9B ──fails its own checks 3 times──► Qwen4-35B-A3B ──fails──► Claude does it (exit 3)
                  │
                  ├─ the model gets: the job type's rules, the 2 most similar corrected answers, a strict JSON shape
                  ├─ Python checks the answer: every quote and number must be in the source, totals are added by Python
                  │
                  └─► REVIEW GATE: Claude checks the answer ──► local.py check <id> passed | fixed | rejected
                                                                     │
                                       a fix becomes: a lesson in the rules + a worked example + a test case
                                       new rules are adopted only if they pass every case the old ones passed
```

<p align="center"><img src="docs/media/step-up.gif" width="100%" alt="Qwen3.5-9B fails its own checks three times, its record drops to 8 of its last 10, and the job moves up to Qwen4-35B-A3B, which passes."></p>

When a model fails, the job steps up and the failure counts against it, so the smaller model has to earn that job type back.

Nothing the local model writes reaches you unchecked. What the loop improves is how often the first draft is already
right, which is what saves Claude's tokens.

## How it learns

<p align="center"><img src="docs/media/learning.gif" width="100%" alt="Claude fixes one line of a summary. The fix becomes a new rule, the new rules version is tested on every summarize case and kept, and the next job passes on the first try."></p>

Every fix Claude makes becomes a rule, a worked example and a test case. A new rules version is adopted only if it
passes every case of that job type, and every version is kept, so the model never starts over.
More in [How the models learn](docs/how-it-learns.md).

## The models (Dec 17 2026)

Each one was picked as the best open model of its size for its job, then tested on this repo's own test set.

| Job | Model | GPU memory loaded | Why it was picked (public numbers, as of Dec 2026) |
|---|---|---|---|
| Hard text and coding jobs, step-ups | Qwen4-35B-A3B (Unsloth UD-IQ4_XS) | about 20 GB, runs alone | #1 of 17 open models 4B to 40B on Artificial Analysis; DeepSWE 61.8, Terminal Bench 4.1 21.2 |
| Everyday text jobs, images, screenshots | Qwen3.5-9B Q4_K_M | about 7 to 9 GB | BFCL-V4 66.1, TAU2 79.1, IFEval 91.5; beat Granite 4.2 8B on our test set |
| PDFs, scans, photos of documents | PaddleOCR-VL-1.6 | about 2 to 4 GB | OmniDocBench v1.6 96.34, #1 |
| The meaning of files, for search | Qwen3-Embedding-0.6B | about 1 to 2 GB | MTEB multilingual 64.34 |
| Search results in the best order | Qwen3-Reranker-0.6B | about 1 to 2 GB | MTEB-R 65.80, MTEB-Code 73.42 |
| Speech to text | Whisper large-v3-turbo on whisper.cpp | about 2 GB while it runs | about 7.5% WER on the Open ASR board, 99 languages, MIT |
| Sums, totals, columns | Python, no model | 0 | exact and free |

Measured on one laptop (RTX 5090 laptop GPU, 24 GB) on Dec 17 2026:

- **At rest:** 0 GB. A job loads its model; a watcher unloads it after a hold worked out from that machine's own load
  times and power draw (10 to 120 seconds), so jobs that come close together share one load.
- **Qwen3.5-9B vs Granite 4.2 8B**, every case run 3 times: 7 of 11 cases passed every run vs 6 of 11, both about
  1.9 s a run at about 77 output tokens a second. Both still miss the same three hard cases, so those job types stay on
  the big model until their rules improve.
- **Smoke tests:** all six models passed on that machine (embedding, reranking, OCR, chat, vision and speech).

## Quick start

On Windows with an NVIDIA GPU (the installer fetches llama.cpp and Qwen4-35B-A3B, each checked against its SHA-256):

```
powershell -ExecutionPolicy Bypass -File install-local-model.ps1
python local.py doctor
python local.py fetch all                     # the smaller models, each checked against its SHA-256
python local.py route                         # which model each job type starts on, and why
python local.py run --job summarize --in "trial\call notes.md" --task "List every decision and every open question" --last
```

On Linux or macOS, put a llama.cpp build in `llama.cpp/` beside `local.py` and set `LOCAL_MODEL_ROOT` to that folder;
everything else is the same.

## Use it from Claude Code

Add something like this to your project's `CLAUDE.md`:

```
## Local models (Helping_Hands)
- For routine, checkable jobs (summarize, extract, rename-list, classify, condense, commit-message), run
  `python local.py run --job <type> --task "..." --in <files>` first, and add `--last` on the last job of a batch.
- Review every answer before using it, then record it: `python local.py check <id> passed`, or
  `fixed`/`rejected` with `--corrected FILE --note "what was wrong and why"`.
- If a lesson is owed, write it into the rules: `python local.py rules <type>`.
- Exit code 3 means the local models gave up: do the job yourself and record it as rejected.
- Never hand it design choices, judgement calls or anything where plausible and right look the same.
```

## Safety

- The models get text in and text out. No tools, no internet, no way to write files.
- `llama-server` listens on 127.0.0.1 only; `local.py` refuses any setting that would change that.
- Every downloaded file is pinned to an exact commit and checked against its SHA-256. A file that fails is kept aside
  and never used, and nothing is ever deleted.
- The laptop has limits: no job starts if other apps already hold too much GPU memory, the GPU waits to cool above
  80 C, and by default jobs run only on mains power.

## More

- [How the models learn](docs/how-it-learns.md): the loop, the test gate and the trust ladder.
- [The models](docs/models.md): fetching, sharing the GPU and the router.
- Run the tests (Linux or macOS, no GPU needed): `python tests/test_local.py` and `python tests/test_fetch.py`.

Not affiliated with Anthropic, Qwen, IBM, PaddlePaddle or OpenAI. Each model keeps its own license.
The code here is MIT licensed.
The README animations use the Jost and Geist typefaces (SIL Open Font License).
