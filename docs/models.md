# The models (Dec 17 2026)

Qwen4-35B-A3B stays the strongest model and does the hard jobs. These smaller ones do what they are best at, each
picked as the best open model of its size for the job.

| Name for `--model` | What it does | Port | GPU memory |
|---|---|---|---|
| `qwen3.5-9b` | everyday text jobs; reads images and screenshots | 8182 | about 9 GB |
| `granite-4.2-8b` | runner-up for everyday jobs, tested against qwen3.5-9b | 8183 | about 8.5 GB |
| `paddleocr-vl-1.6` | PDF pages, scans and photos of documents to text | 8184 | about 4 GB |
| `qwen3-embedding-0.6b` | the meaning of files, for search and the map | 8185 | about 2 GB |
| `qwen3-reranker-0.6b` | puts search results in the best order | 8186 | about 2 GB |
| `whisper-large-v3-turbo` | speech to text, run by whisper.cpp (no server) | none | about 2 GB while it runs |

## Commands

```
python local.py fetch all                    # or name some; each file checked against its SHA-256
python local.py models                       # what is fetched, and how big
python local.py route                        # which model each job type starts on, and why
python local.py --model qwen3.5-9b smoke     # one small known job, to show it works here
python local.py --model qwen3.5-9b eval --repeat 3 --last
python local.py transcribe "voice note.wav"
```

## How fetch keeps the files safe

- Files come only from Hugging Face and, for the whisper.cpp program, GitHub releases.
- The SHA-256 of each file is read from Hugging Face itself, and the download is pinned to the exact commit.
- whisper.cpp's zip is checked against the SHA-256 digest GitHub keeps for it, and a zip with a path that would land
  outside its folder is refused.
- A download that stops picks up where it left off next time.
- A file that fails its check is kept aside as `.bad-<time>` and never used. Nothing is ever deleted; a replaced file
  is kept as `.old-<time>`.
- Every fetch is recorded in `models.lock.json` (what is in use) and `models.lock.history.jsonl` (every fetch, kept).

## Sharing the GPU

- The main model runs alone. Before it loads, small models that are loaded but idle unload. Before a small model
  loads, an idle main model unloads. Small models share the GPU with each other.
- A model that a job is using is never stopped to make room. The other load waits instead.
- Each model has its own adaptive hold, worked out from its own load times, so a small model that reloads in seconds
  is held for less.

## Which model does a job (the router)

- Each job type starts on the cheapest model that has earned it: one that passed 9 of its last 10 runs of that job
  type under the rules in force. Test runs count each run of each case; real jobs count once Claude has checked them
  (passed counts for it, fixed or rejected against it). `python local.py route` shows where each job type starts and why.
- A job that fails its own checks three times on a small model steps up to the main model, which loads alone. Past
  the main model, Claude does the job. Every answer still goes through Claude's check, whichever model wrote it.
- Rules are shared: each job type has one rules file, and a new version resets every model's record for it, so each
  model earns the job type again under the new rules.
- `--model qwen3.5-9b run ...` starts a job on that model anyway (it still steps up if it fails).
