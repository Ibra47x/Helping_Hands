#!/usr/bin/env python3
"""local.py: lets Claude Code hand routine, text-only jobs to a local model (Qwen4-35B-A3B on llama.cpp) and logs each one.

Standard library only. It returns text and nothing else: the model gets no tools, no internet and no way to write files.
The only things this script writes are its own log, the answers it saves beside the log, and its small state file.

  python local.py doctor                      checks the install: files, hashes, flags, GPU, power
  python local.py start                       loads the model (only if the laptop is in a fit state)
  python local.py run --job summarize --in notes.md --task "List the decisions and open questions"
  python local.py check JOB_ID passed                                  Claude passed the answer as written
  python local.py check JOB_ID fixed --corrected FIXED.json --note "..."   Claude fixed it (or rejected: Claude redid it)
  python local.py rules summarize                     the rules in force and the lessons owed
  python local.py rules summarize --set NEW.md --from JOB_ID --reason "..."   adopt new rules (tested on every case first)
  python local.py eval [--job summarize]              run the test cases against the rules in force
  python local.py board                               quality over time, per job type
  python local.py stats                               the trust ladder: how far each job type has earned less checking
  python local.py export-training --out pairs.jsonl   every checked answer, as fine-tuning examples
  python local.py stop                                unloads the model and frees the GPU
  python local.py status                              is the model loaded, is its watcher running, GPU memory now
  python local.py idle                                unloads it now if nothing has used it for the hold time
  python local.py run ... --last                      the last job of a batch: unload straight after it
  python local.py route                               which model each job type starts on, and why

Which model does a job (the router): each job type starts on the cheapest model that has earned it, which means it
passed 9 of its last 10 runs of that job type under the rules in force (test runs and jobs Claude checked). A job that
fails its own checks steps up to the next model, and past the main model Claude does it. So the main model loads only
for the jobs that need it.

The model is off unless a job needs it: nothing starts it with Windows or at sign-in. A job loads it, and a small watcher
that starts and ends with it unloads it after the hold time. The hold is worked out, not fixed: a reload costs its measured
load time and power, keeping the model costs its measured idle power and 20 GB of GPU memory, and the watcher picks the hold
that would have cost the least over the last 200 gaps between jobs (10 to 120 seconds; see hold_policy). Jobs that come
close together share one load; a lone job is unloaded within seconds. The watcher is part of local.py ("local.py watch"),
has no window and no timer entry in Windows, and closes itself when the model stops. Each load and unload is a line in
server-events.jsonl beside config.json (load time, power while loading, idle and at rest, GPU memory before and after).

How the answers get better over time (the loop, in harness.py): each job type has a rules file; every answer is checked by
Python and then by Claude; a corrected answer becomes a worked example and a test case; Claude writes the lesson into the
rules; a new rules version is adopted only if it passes every case the old one passed. No job runs while a lesson is owed.

Every job is one line in the log (an open format, so any tool can read it):
  {"v": 1, "type": "job", "id": ..., "time": ..., "agent": "local.py", "model": ..., "model_file": ..., "job": ...,
   "inputs": [{"path": ..., "sha256": ..., "bytes": ...}], "answer": <path of the saved answer>, "answer_sha256": ...,
   "seconds": ..., "tokens_in": ..., "tokens_out": ..., "thinking": false, "gpu": {"vram_mb": ..., "temp_c": ...}}
and Claude's check of the answer is a second line:
  {"v": 1, "type": "check", "job": <job id>, "time": ..., "result": "passed"|"fixed"|"rejected", "by": "Claude", "note": ..., "session": ...}
a change to a job type's rules (adopted or refused), a lesson that needed no change, and a test run are lines too:
  {"v": 1, "type": "rules", "job_type": ..., "status": "adopted"|"refused", "rules_version": ..., "file": ..., "from_jobs": [...], "reason": ..., "eval": {...}}
  {"v": 1, "type": "lesson", "job_type": ..., "changed": false, "from_jobs": [...], "reason": ...}
  {"v": 1, "type": "eval", "job_type": ..., "rules_version": ..., "passed": ..., "total": ..., "cases": {case id: [passed, why]}}
"""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, time, urllib.error, urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # harness.py sits beside this file
import harness                                                # noqa: E402
from harness import JOBS                                      # noqa: E402

# ------------------------------------------------------------------ where things are (one folder each, nothing else touched)
HOME = Path(os.environ.get('USERPROFILE') or Path.home())

def documents():
    """The real Documents folder (Windows may have moved it, for example into OneDrive)."""
    if os.name == 'nt':
        try:
            import ctypes
            from ctypes import wintypes
            buf = ctypes.create_unicode_buffer(wintypes.MAX_PATH)
            if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buf) == 0 and buf.value:   # 5 = My Documents
                return Path(buf.value)
        except (OSError, AttributeError):
            pass
    return HOME / 'Documents'

ROOT = Path(os.environ.get('LOCAL_MODEL_ROOT') or documents() / 'Local model')
LOG = Path(os.environ.get('LOCAL_MODEL_LOG') or documents() / 'Claude Archive' / 'Local model log')
CONFIG = ROOT / 'config.json'
# Windows' own tools by full path, so a same-named program in the working folder is never run instead
SYS32 = Path(os.environ.get('SystemRoot') or r'C:\Windows') / 'System32'
# Windows: the helper programs run with no console window, so the watcher (which has no window) never flashes one
NOWIN = {'creationflags': 0x08000000} if os.name == 'nt' else {}
STATE = ROOT / 'state.json'          # the running server's pid and the time of the last job
EVENTS = ROOT / 'server-events.jsonl'   # each load and unload: how long the load took, GPU memory before and after
WATCH = ROOT / 'watcher.json'        # the watcher's pid, the server it watches and when it last looked
LOCK = ROOT / 'models.lock.json'     # every extra model fetched: its exact file, source commit and SHA-256
MODEL = None                         # the --model in use (None: the main model in config.json)

# The other models local.py can fetch and serve. Each is picked as the best in its size class at agentic control and coding,
# or at its specialty (sources and runner-ups: "Local model plan" v11). The files come from Hugging Face; fetch reads each file's
# SHA-256 from Hugging Face itself, checks the download against it and pins the exact commit in models.lock.json.
# Several candidates per file, tried in order, so a renamed file in one repo doesn't stop the fetch.
CATALOG = {
    'qwen3.5-9b': {'role': 'everyday text jobs, images and screenshots', 'name': 'Qwen3.5-9B Q4_K_M', 'license': 'Apache-2.0',
                   'model': [('unsloth/Qwen3.5-9B-GGUF', '*-Q4_K_M.gguf'), ('bartowski/Qwen_Qwen3.5-9B-GGUF', '*-Q4_K_M.gguf')],
                   'mmproj': [('unsloth/Qwen3.5-9B-GGUF', 'mmproj-F16.gguf'), ('unsloth/Qwen3.5-9B-GGUF', 'mmproj*F16*.gguf'),
                              ('bartowski/Qwen_Qwen3.5-9B-GGUF', 'mmproj*f16*.gguf')],
                   'port': 8182, 'ctx': 32768, 'vram_need_mb': 9000,
                   'args': ['--n-gpu-layers', '99', '--flash-attn', 'on', '--parallel', '1', '--threads', '8', '--no-webui']},
    'granite-4.2-8b': {'role': 'everyday text jobs (runner-up, tested against qwen3.5-9b)', 'name': 'Granite 4.2 8B Q4_K_M',
                       'license': 'Apache-2.0', 'model': [('bartowski/granite-4.2-8b-GGUF', 'granite-4.2-8b-Q4_K_M.gguf')],
                       'port': 8183, 'ctx': 32768, 'vram_need_mb': 8500,
                       'args': ['--n-gpu-layers', '99', '--flash-attn', 'on', '--parallel', '1', '--threads', '8', '--no-webui']},
    'paddleocr-vl-1.6': {'role': 'PDF pages, scans and photos of documents to text', 'name': 'PaddleOCR-VL-1.6', 'license': 'Apache-2.0',
                         'model': [('PaddlePaddle/PaddleOCR-VL-1.6-GGUF', 'PaddleOCR-VL-1.6*.gguf', 'mmproj')],
                         'mmproj': [('PaddlePaddle/PaddleOCR-VL-1.6-GGUF', '*mmproj*.gguf')],
                         'port': 8184, 'ctx': 16384, 'vram_need_mb': 4000,
                         'args': ['--n-gpu-layers', '99', '--parallel', '1', '--threads', '8', '--no-webui', '--temp', '0']},
    'qwen3-embedding-0.6b': {'role': 'meaning of files for search and the map (embeddings)', 'name': 'Qwen3-Embedding-0.6B Q8_0',
                             'license': 'Apache-2.0', 'model': [('Qwen/Qwen3-Embedding-0.6B-GGUF', '*Q8_0.gguf'),
                                                                ('ggml-org/Qwen3-Embedding-0.6B-GGUF', '*Q8_0.gguf')],
                             'port': 8185, 'ctx': 8192, 'vram_need_mb': 2000,
                             'args': ['--n-gpu-layers', '99', '--embedding', '--pooling', 'last', '--threads', '8', '--no-webui']},
    'qwen3-reranker-0.6b': {'role': 'puts search results in the best order (reranking)', 'name': 'Qwen3-Reranker-0.6B Q8_0',
                            'license': 'Apache-2.0', 'model': [('ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF', '*.gguf')],
                            'port': 8186, 'ctx': 8192, 'vram_need_mb': 2000,
                            'args': ['--n-gpu-layers', '99', '--reranking', '--threads', '8', '--no-webui']},
    'whisper-large-v3-turbo': {'role': 'speech to text (voice notes, calls, show audio), run by whisper.cpp, no server',
                               'name': 'Whisper large-v3-turbo Q8_0', 'license': 'MIT',
                               'model': [('ggerganov/whisper.cpp', 'ggml-large-v3-turbo-q8_0.bin')],
                               'program': ('ggml-org/whisper.cpp', r'(?i)^whisper-.*(cublas|cuda).*12.*x64.*\.zip$')},
}
SERVED = [k for k, v in CATALOG.items() if 'port' in v]

DEFAULTS = {
    'server': 'llama.cpp/llama-server.exe' if os.name == 'nt' else 'llama.cpp/llama-server',
    'model_file': 'models/Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf',
    'model_name': 'Qwen4-35B-A3B UD-IQ4_XS',
    'model_sha256': {
        'Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf': '9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832',
        'Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf': '419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4',
    },
    'host': '127.0.0.1',              # never anything else: the server must not be reachable from the network
    'port': 8181,
    'ctx': 32768,                     # 32K tokens: room for real jobs, small enough to keep the GPU memory in check
    'max_answer_tokens': 4096,
    # the per-layer token table (the "engram") stays on the SSD and is read when needed, as Unsloth recommends
    'extra_args': ['--load-mode', 'mmap', '--lazy-mode', 'on', '-ot', 'per_layer_token_embd=CPU',
                   '--n-gpu-layers', '99', '--flash-attn', 'on', '--parallel', '1', '--threads', '8', '--no-webui'],
    # laptop limits
    'vram_limit_mb': 22528,           # 22 GB of the 24 GB, so Windows and the screen keep room
    'other_apps_vram_limit_mb': 2048, # if something else already uses more than this, no jobs
    'pause_above_c': 80, 'resume_below_c': 70, 'max_wait_cool_s': 600,
    'ac_only': True,
    # how long the model stays loaded after a job: 'auto' holds it only while holding costs less than loading it again,
    # learned from this laptop's own measurements (see hold_policy); a number of seconds fixes it
    'idle_unload_s': 'auto',
    'hold_min_s': 10, 'hold_max_s': 120,   # 'auto' stays between these; 120 s is the most it is ever kept without use
    'hold_floor_w': 10,               # the least a loaded, unused model is counted to cost: it also keeps 20 GB of GPU memory from other apps
    'watch_poll_s': 10,               # how often the watcher looks at most (it looks more often when the hold is short)
    'answer_timeout_s': 900,
    'load_timeout_s': 420,
}

def big_dir(c):
    """Where the large files live (beside the main model's folder, outside OneDrive): the folder that holds models/."""
    if c.get('big_dir'):
        return Path(c['big_dir'])
    mf = Path(c['model_file'])
    mf = mf if mf.is_absolute() else ROOT / mf
    for p in mf.parents:
        if p.name == 'models':
            return p.parent
    return ROOT

def read_lock():
    try:
        d = json.loads(LOCK.read_text(encoding='utf-8'))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}

def model_profile(c, name):
    """The settings that serve one of the CATALOG models in place of the main one: its own files (from models.lock.json),
    port, context, flags and GPU budget. Its state, watcher and load history are its own files too (see use_model)."""
    spec, got = CATALOG[name], read_lock().get(name)
    if 'port' not in spec:
        sys.exit(f'{name} is not served by llama-server; it has its own command.')
    if not got or not got.get('files'):
        sys.exit(f'{name} is not fetched yet: python local.py fetch {name}')
    files = {f['kind']: f for f in got['files']}
    args = list(spec['args'])
    if 'mmproj' in files:
        args += ['--mmproj', files['mmproj']['path']]
    return {'model_file': files['model']['path'], 'model_name': spec['name'], 'port': spec['port'], 'ctx': spec['ctx'],
            'model_sha256': {Path(f['path']).name: f['sha256'] for f in got['files']}, 'extra_args': args,
            # this model may load beside whatever else is on the GPU, as long as both stay under the limit
            'other_apps_vram_limit_mb': max(c['other_apps_vram_limit_mb'], c['vram_limit_mb'] - spec['vram_need_mb'])}

def use_model(name):
    """Serve a CATALOG model instead of the main one: its own state, watcher and load history, so each model keeps its
    own adaptive hold (a small model reloads in seconds, so it is held for less)."""
    global MODEL, STATE, EVENTS, WATCH
    if name and name not in CATALOG:
        sys.exit(f'Unknown model "{name[:40]}". The models are: ' + ', '.join(CATALOG))
    MODEL = name or None   # None: back to the main model
    sfx = f'-{name}' if name else ''
    STATE, EVENTS, WATCH = ROOT / f'state{sfx}.json', ROOT / f'server-events{sfx}.jsonl', ROOT / f'watcher{sfx}.json'

# ------------------------------------------------------------------ fetching the other models, checksum-checked
# Hugging Face and GitHub only. A test may point these at a stand-in on 127.0.0.1, and at nothing else.
def _base(var, default):
    v = os.environ.get(var)
    return v.rstrip('/') if v and re.match(r'^http://127\.0\.0\.1:\d+$', v.rstrip('/')) else default
HF = _base('LOCAL_MODEL_HF', 'https://huggingface.co')
GH = _base('LOCAL_MODEL_GH', 'https://api.github.com')
PREFER = ['Q4_K_M', 'Q8_0', 'F16', 'BF16', 'F32']   # when a pattern matches several files: the first of these, then the smallest

def http_json(u):
    req = urllib.request.Request(u, headers={'User-Agent': 'local.py', 'Accept': 'application/json'})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode('utf-8'))

def hf_pick(repo, pattern, exclude=None, prefer=None):
    """The one file in a Hugging Face repo that matches: its path, size, SHA-256 (from Hugging Face itself) and the exact
    commit, so the download is pinned and checked. None when nothing matches."""
    from fnmatch import fnmatch
    commit = http_json(f'{HF}/api/models/{repo}')['sha']
    tree = http_json(f'{HF}/api/models/{repo}/tree/{commit}?recursive=true')
    hits = [t for t in tree if t.get('type') == 'file' and fnmatch(t['path'].rsplit('/', 1)[-1], pattern)
            and not (exclude and exclude.lower() in t['path'].lower()) and (t.get('lfs') or {}).get('oid')]
    if not hits:
        return None
    order = prefer or PREFER
    rank = lambda t: (next((i for i, q in enumerate(order) if q.lower() in t['path'].lower()), len(order)), t['lfs']['size'])
    t = sorted(hits, key=rank)[0]
    return {'repo': repo, 'commit': commit, 'file': t['path'], 'size': t['lfs']['size'], 'sha256': t['lfs']['oid'],
            'url': f'{HF}/{repo}/resolve/{commit}/{t["path"]}'}

def download(src, dest):
    """Download to dest.part, picking up where an earlier try stopped, and keep it only if its SHA-256 matches.
    A file that doesn't match is kept aside as .bad-<time> (never deleted) and the fetch stops."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == src['size'] and sha256(dest) == src['sha256']:
        say(f'  already here and checked: {dest.name}'); return True
    free = shutil.disk_usage(dest.parent).free
    part = dest.with_name(dest.name + '.part')
    have = part.stat().st_size if part.exists() else 0
    if free < src['size'] - have + (2 << 30):
        say(f'  not enough free disk for {dest.name}: needs {src["size"] / 2**30:.1f} GB plus 2 GB spare, {free / 2**30:.1f} GB free'); return False
    if have > src['size']:
        part.rename(part.with_name(f'{dest.name}.bad-{int(time.time())}')); have = 0
    if have < src['size']:
        req = urllib.request.Request(src['url'], headers={'User-Agent': 'local.py', **({'Range': f'bytes={have}-'} if have else {})})
        say(f'  downloading {dest.name}, {src["size"] / 2**30:.2f} GB' + (f', resuming at {have / 2**30:.2f} GB' if have else ''))
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                mode = 'ab' if have and r.status == 206 else 'wb'
                got, last = (have if mode == 'ab' else 0), time.time()
                with open(part, mode) as fh:
                    while True:
                        b = r.read(1 << 20)
                        if not b: break
                        fh.write(b); got += len(b)
                        if time.time() - last > 30:
                            say(f'    {got / 2**30:.2f} of {src["size"] / 2**30:.2f} GB'); last = time.time()
        except (urllib.error.URLError, OSError) as ex:
            say(f'  the download stopped ({ex}); run fetch again to resume it'); return False
    h = sha256(part)
    if h != src['sha256']:
        bad = part.with_name(f'{dest.name}.bad-{int(time.time())}'); part.rename(bad)
        say(f'  CHECKSUM MISMATCH for {dest.name}: expected {src["sha256"]}, got {h}. Kept aside as {bad.name}; nothing installed.')
        return False
    if dest.exists():
        dest.rename(dest.with_name(f'{dest.name}.old-{int(time.time())}'))   # never delete: an older copy is kept beside it
    part.rename(dest)
    say(f'  checked: SHA-256 matches Hugging Face ({h[:16]}...)'); return True

def gh_program(repo, pattern, dest_root):
    """whisper.cpp's Windows CUDA build: the zip in the newest release that has one, checked against the SHA-256 digest
    GitHub keeps for it, unpacked into its own folder (refusing any entry that would land outside it)."""
    import zipfile
    rel = a = None; seen = []
    for r in http_json(f'{GH}/repos/{repo}/releases?per_page=10'):
        if r.get('draft') or r.get('prerelease'):
            continue
        names = [x.get('name', '') for x in r.get('assets', [])]; seen.append(f'{r.get("tag_name")}: {", ".join(names)[:300]}')
        hits = [x for x in r.get('assets', []) if re.search(pattern, x.get('name', '')) and str(x.get('digest') or '').startswith('sha256:')]
        if hits:
            rel, a = r, hits[0]; break
    if not a:
        say(f'  no release of {repo} has a Windows CUDA 12 zip with a SHA-256 digest. Release files seen:\n    ' + '\n    '.join(seen[:4]))
        return None
    digest = a['digest']
    folder = dest_root / f'whisper.cpp {rel.get("tag_name", "latest")}'
    z = folder.parent / a['name']
    if not download({'url': a['browser_download_url'], 'size': a['size'], 'sha256': digest[7:]}, z):
        return None
    with zipfile.ZipFile(z) as zf:
        for m in zf.namelist():
            target = (folder / m).resolve()
            if folder.resolve() not in target.parents and target != folder.resolve():
                say(f'  refused: {a["name"]} holds a path outside its folder ({m[:80]})'); return None
        zf.extractall(folder)
    exe = next((p for p in folder.rglob('whisper-cli*') if p.suffix.lower() in ('.exe', '')), None)
    if not exe:
        say(f'  {a["name"]} has no whisper-cli program in it'); return None
    return {'repo': repo, 'tag': rel.get('tag_name'), 'zip': a['name'], 'sha256': digest[7:], 'path': str(exe)}

def write_lock(lock):
    tmp = LOCK.with_name(LOCK.name + '.tmp')
    tmp.write_text(json.dumps(lock, indent=1), encoding='utf-8'); os.replace(tmp, LOCK)

def fetch(c, names):
    names = list(CATALOG) if names in ([], ['all']) else names
    bad = [n for n in names if n not in CATALOG]
    if bad:
        sys.exit('Unknown model(s): ' + ', '.join(b[:40] for b in bad) + '. The models are: ' + ', '.join(CATALOG))
    root, ok_all = big_dir(c), True
    for n in names:
        spec = CATALOG[n]; say(f'{n}: {spec["name"]} ({spec["license"]})')
        entry = {'fetched': now_iso(), 'files': []}
        try:
            for kind in ('model', 'mmproj'):
                if kind not in spec: continue
                src = None
                for cand in spec[kind]:
                    src = hf_pick(*cand[:3], prefer=['F16', 'BF16', 'Q8_0'] if kind == 'mmproj' else None)
                    if src: break
                if not src:
                    say(f'  no {kind} file found in ' + ', '.join(x[0] for x in spec[kind])); raise LookupError
                dest = root / 'models' / n / src['file'].rsplit('/', 1)[-1]
                if not download(src, dest): raise LookupError
                entry['files'].append({'kind': kind, 'repo': src['repo'], 'commit': src['commit'], 'file': src['file'],
                                       'path': str(dest), 'size': src['size'], 'sha256': src['sha256']})
            if 'program' in spec:
                prog = gh_program(*spec['program'], root)
                if not prog: raise LookupError
                entry['program'] = prog
        except LookupError:
            ok_all = False; continue
        except (urllib.error.URLError, OSError, ValueError, KeyError) as ex:
            say(f'  could not reach the source: {ex}'); ok_all = False; continue
        lock = read_lock(); lock[n] = entry; write_lock(lock)
        with open(ROOT / 'models.lock.history.jsonl', 'a', encoding='utf-8') as fh:   # every fetch, kept
            fh.write(json.dumps({'model': n, **entry}) + '\n')
        say(f'  ready: {sum(f["size"] for f in entry["files"]) / 2**30:.2f} GB in {root / "models" / n}')
    return ok_all

def models_cmd(c):
    lock = read_lock(); total = 0
    for n, spec in CATALOG.items():
        got = lock.get(n)
        size = sum(f['size'] for f in got['files']) if got else 0; total += size
        where = f'port {spec["port"]}, needs about {spec["vram_need_mb"] / 1024:.0f} GB of GPU memory' if 'port' in spec else 'run by whisper.cpp'
        say(f'{n}: {spec["role"]}. {where}. ' + (f'Fetched {got["fetched"][:10]}, {size / 2**30:.2f} GB, SHA-256 checked.' if got else 'Not fetched.'))
    say(f'Fetched in all: {total / 2**30:.2f} GB.')

def others_running(c):
    """The other model servers this laptop has running now (the main one and the CATALOG ones), with whether a job uses them."""
    out = []
    for n in [None] + SERVED:
        if n == MODEL: continue
        p = ROOT / (f'state-{n}.json' if n else 'state.json')
        try:
            st = json.loads(p.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if pid_alive(st.get('pid'), c):
            out.append((n, is_busy(c, st)))
    return out

def make_room(c):
    """The main model runs alone on the GPU. Before it loads, the small models that are loaded but idle unload; before a
    small one loads, an idle main model unloads (small ones share the GPU with each other). A model a job is using is
    never stopped: the load waits instead (returns why)."""
    why = []
    for n, in_use in others_running(c):
        if bool(MODEL) == bool(n):
            continue   # small beside small: they fit together
        if in_use:
            why.append(f'{n or "The main model"} is running a job; this model loads once it is done.')
        else:
            subprocess.run([sys.executable, str(Path(__file__).resolve()), *(['--model', n] if n else []), 'stop'],
                           capture_output=True, timeout=60, **NOWIN)
    return why


def cfg():
    c = dict(DEFAULTS)
    if CONFIG.exists():
        user = json.loads(CONFIG.read_text(encoding='utf-8-sig'))
        c.update(user); c['_set'] = sorted(user)
    if MODEL:
        c.update(model_profile(c, MODEL))
    if c['host'] not in ('127.0.0.1', 'localhost'):
        sys.exit('local.py refuses to run: the server must listen on 127.0.0.1 only.')
    if any(str(x).split('=')[0] in ('--host', '--port', '--api-key', '--path') for x in c['extra_args']):
        sys.exit('local.py refuses to run: extra_args may not set the address, port, key or a web folder (127.0.0.1 only).')
    return c

def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z')

def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(chunk), b''):
            h.update(b)
    return h.hexdigest()

def load_state():
    try:
        return json.loads(STATE.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}

def save_state(s):
    ROOT.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix('.tmp')
    tmp.write_text(json.dumps(s), encoding='utf-8')
    os.replace(tmp, STATE)

def say(msg):
    print(msg, flush=True)

def _num(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None

def _median(xs):
    xs = sorted(x for x in xs if x is not None)
    return xs[len(xs) // 2] if xs else None

def _t(iso):
    try:
        return datetime.fromisoformat(str(iso).replace('Z', '+00:00')).timestamp()
    except ValueError:
        return None

def job_gaps(limit=200):
    """Seconds between one job ending and the next starting, from the job log (most recent last)."""
    spans = []
    for r in all_lines():
        if r.get('type') == 'job':
            end, secs = _t(r.get('time')), _num(r.get('seconds'))
            if end is not None and secs is not None:
                spans.append((end - secs, end))
    spans.sort()
    return [max(0.0, b[0] - a[1]) for a, b in zip(spans, spans[1:])][-limit:]

def hold_policy(c):
    """How long to keep the model loaded after a job, and why. Keeping it costs power and holds 20 GB of GPU memory;
    unloading costs a reload (time and power) if another job comes. 'auto' weighs the two with this laptop's own numbers:
    - the reload: the median measured load time x the extra power drawn while loading;
    - the hold: the extra power a loaded, unused model draws (at least hold_floor_w);
    - the gaps between past jobs: it picks the hold that would have cost the least energy over the last 200 gaps.
      With fewer than 8 gaps it holds for the break-even time (reload energy / hold power), which never costs more than
      twice the best choice made with hindsight. Always between hold_min_s and hold_max_s."""
    lo, hi = float(c['hold_min_s']), float(c['hold_max_s'])
    v, user = c.get('idle_unload_s'), c.get('_set') or ()
    if 'idle_unload_min' in c and 'idle_unload_s' not in user and _num(c['idle_unload_min']) is not None:
        return max(5.0, c['idle_unload_min'] * 60), 'set in config.json (idle_unload_min)'
    if _num(v) is not None:
        return max(5.0, float(v)), 'set in config.json'
    ev = events()[-400:]
    loads = [e for e in ev if e.get('type') == 'load' and _num(e.get('seconds')) is not None][-20:]
    if not loads:
        return hi, 'no load measured yet'
    load_s = _median([e['seconds'] for e in loads])
    load_w = _median([_num(e.get('load_power_w')) for e in loads])
    rest_w = _median([_num(e.get('rest_power_w')) for e in loads] + [_num(e.get('power_after_w')) for e in ev if e.get('type') == 'unload'])
    idle_w = _median([_num(e.get('idle_power_w')) for e in ev if e.get('type') == 'unload'])
    extra_load = max(20.0, (load_w - rest_w) if load_w is not None and rest_w is not None else 60.0)
    hold_w = max(float(c['hold_floor_w']), (idle_w - rest_w) if idle_w is not None and rest_w is not None else 0.0)
    reload_j = load_s * extra_load
    breakeven = reload_j / hold_w
    gaps = job_gaps()
    why = f'a reload takes {load_s:.0f} s and about {reload_j / 1000:.1f} kJ; holding costs about {hold_w:.0f} W'
    if len(gaps) >= 8:
        def cost(T):
            return sum(hold_w * g if g <= T else hold_w * T + reload_j for g in gaps)
        cands = {lo, hi, min(max(breakeven, lo), hi)} | {g + 1 for g in gaps if lo <= g + 1 <= hi}
        T = min(sorted(cands), key=cost)
        why += f'; best over the last {len(gaps)} gaps between jobs'
    else:
        T = breakeven
        why += '; break-even until 8 gaps between jobs are logged'
    return min(max(T, lo), hi), why

def idle_limit_s(c):
    return hold_policy(c)[0]

def span(secs):
    secs = round(secs)
    if secs < 120: return f'{secs} seconds'
    return f'{secs // 60} minutes' + (f' {secs % 60} seconds' if secs % 60 else '')

def event(line):
    """One line per load or unload, kept beside config.json (not in the log folder, which holds the jobs)."""
    try:
        ROOT.mkdir(parents=True, exist_ok=True)
        with open(EVENTS, 'a', encoding='utf-8') as fh:
            fh.write(json.dumps({'time': now_iso(), **line}, ensure_ascii=False) + '\n')
    except OSError:
        pass

def events():
    try:
        out = []
        for l in EVENTS.read_text(encoding='utf-8').splitlines():
            try:
                d = json.loads(l)
            except ValueError:
                continue
            if isinstance(d, dict): out.append(d)
        return out
    except OSError:
        return []

# ------------------------------------------------------------------ laptop health
def gpu():
    """VRAM used/total (MB), temperature (C) and power draw from nvidia-smi, or None when it can't be read."""
    exe = shutil.which('nvidia-smi')
    if not exe:
        return None
    try:
        out = subprocess.run([exe, '--query-gpu=memory.used,memory.total,temperature.gpu,power.draw',
                              '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=15, **NOWIN).stdout
        used, total, temp, power = [x.strip() for x in out.strip().splitlines()[0].split(',')]
        num = lambda v: float(v) if v.replace('.', '', 1).isdigit() else None
        return {'vram_mb': num(used), 'vram_total_mb': num(total), 'temp_c': num(temp), 'power_w': num(power)}
    except (OSError, IndexError, ValueError, subprocess.SubprocessError):
        return None

def on_ac_power():
    """True on the charger, False on battery, None when it can't tell (a desktop, or not Windows)."""
    if os.name != 'nt':
        return None
    import ctypes
    class SPS(ctypes.Structure):
        _fields_ = [('ACLineStatus', ctypes.c_ubyte), ('BatteryFlag', ctypes.c_ubyte), ('BatteryLifePercent', ctypes.c_ubyte),
                    ('SystemStatusFlag', ctypes.c_ubyte), ('BatteryLifeTime', ctypes.c_ulong), ('BatteryFullLifeTime', ctypes.c_ulong)]
    s = SPS()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)):
        return None
    return {0: False, 1: True}.get(s.ACLineStatus)

def fit_to_start(c, ours_loaded=False):
    """Reasons the laptop shouldn't load or use the model right now (empty list = fine)."""
    why = []
    ac = on_ac_power()
    if c['ac_only'] and ac is False:
        why.append('The laptop is on battery. Plug it in to use the local model.')
    g = gpu()
    if g is None:
        why.append('nvidia-smi could not be read, so the GPU can\'t be checked.')
        return why
    if not ours_loaded and g['vram_mb'] is not None and g['vram_mb'] > c['other_apps_vram_limit_mb']:
        why.append(f"Another app is using {g['vram_mb']:.0f} MB of GPU memory (limit {c['other_apps_vram_limit_mb']} MB). Close it or wait.")
    if g['temp_c'] is not None and g['temp_c'] >= c['pause_above_c']:
        why.append(f"The GPU is at {g['temp_c']:.0f} C (pause above {c['pause_above_c']} C).")
    return why

def wait_cool(c):
    """Before each job: if the GPU is hot, wait until it is below the resume mark (or give up)."""
    g = gpu()
    if not g or g['temp_c'] is None or g['temp_c'] < c['pause_above_c']:
        return True
    say(f"GPU at {g['temp_c']:.0f} C, pausing until it is below {c['resume_below_c']} C.")
    t0 = time.time()
    while time.time() - t0 < c['max_wait_cool_s']:
        time.sleep(15)
        g = gpu()
        if g and g['temp_c'] is not None and g['temp_c'] < c['resume_below_c']:
            return True
    return False

# ------------------------------------------------------------------ the server
def url(c, path):
    return f"http://{c['host']}:{c['port']}{path}"

def healthy(c):
    try:
        with urllib.request.urlopen(url(c, '/health'), timeout=3) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError):
        return False

def pid_alive(pid, c=None):
    """True only if this PID is running and is our llama-server. Windows reuses PIDs, so after a crash the old number
    may belong to another program; checking the program name keeps stop and idle from ever closing that program."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    name = Path((c or DEFAULTS)['server']).name.lower()
    if os.name == 'nt':
        out = subprocess.run([str(SYS32 / 'tasklist.exe'), '/FI', f'PID eq {pid}', '/FO', 'CSV', '/NH'], capture_output=True, text=True, **NOWIN).stdout
        for row in out.splitlines():
            cells = [x.strip('"') for x in row.split('","')]
            if len(cells) > 1 and cells[1].strip('"') == str(pid):
                return cells[0].strip('"').lower() == name
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        return name in Path(f'/proc/{pid}/cmdline').read_bytes().decode('utf-8', 'replace').lower()
    except OSError:
        return True   # no /proc (macOS): the PID check alone

def start(c, quiet=False):
    st = load_state()
    if pid_alive(st.get('pid'), c):
        # ours is running: ready, or still loading because another run started it. Never start a second server.
        t0 = time.time()
        while time.time() - t0 < c['load_timeout_s']:
            if healthy(c):
                ensure_watcher(c, st['pid'])
                return True
            if not pid_alive(st.get('pid'), c):
                break
            time.sleep(2)
        else:
            say('The local model is still loading after the time allowed. Try again later, or run "python local.py stop".'); return False
    why = make_room(c)
    why = why or fit_to_start(c)
    if why:
        say('Not starting the local model:\n- ' + '\n- '.join(why)); return False
    server, model = ROOT / c['server'], ROOT / c['model_file']
    for p in (server, model):
        if not p.exists():
            say(f'Missing: {p}. Run the install first.'); return False
    LOG.mkdir(parents=True, exist_ok=True)
    args = [str(server), '-m', str(model), '--host', c['host'], '--port', str(c['port']), '-c', str(c['ctx'])] + list(c['extra_args'])
    out = open(LOG / 'server.log', 'ab')
    flags = 0x00000200 | 0x08000000 if os.name == 'nt' else 0   # new process group, no console window
    # keep the GPU code the driver compiles on first load (the CUDA 12.4 build on an RTX 50 GPU), so later starts are quick;
    # this only applies to this one process and changes no setting
    env = dict(os.environ); env.setdefault('CUDA_CACHE_MAXSIZE', str(c.get('cuda_cache_bytes', 4 << 30)))
    before = gpu() or {}
    t0 = time.time()
    p = subprocess.Popen(args, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, creationflags=flags, cwd=str(server.parent), env=env)
    st = load_state()   # keep any busy marks: the job that asked for this load is already marked
    st.update({'pid': p.pid, 'started': now_iso(), 'started_at': time.time(), 'last_used': time.time()})
    save_state(st)
    ensure_watcher(c, p.pid)   # from here on, the model unloads itself once nothing uses it
    if not quiet:
        say(f'Loading {c["model_name"]} (pid {p.pid}) ...')
    watts = []
    while time.time() - t0 < c['load_timeout_s']:
        if p.poll() is not None:
            say(f'llama-server stopped while loading (exit {p.returncode}). See {LOG / "server.log"}.'); return False
        if healthy(c):
            g = gpu()
            event({'type': 'load', 'pid': p.pid, 'seconds': round(time.time() - t0, 1), 'ctx': c['ctx'],
                   'vram_before_mb': before.get('vram_mb'), 'rest_power_w': before.get('power_w'),
                   'load_power_w': round(sum(watts) / len(watts), 1) if watts else (g or {}).get('power_w'),
                   'vram_mb': (g or {}).get('vram_mb'), 'temp_c': (g or {}).get('temp_c')})
            if g and g['vram_mb'] and g['vram_mb'] > c['vram_limit_mb']:
                stop(c); say(f"Stopped: loading used {g['vram_mb']:.0f} MB of GPU memory, over the {c['vram_limit_mb']} MB limit.")
                return False
            if not quiet:
                say(f"Ready in {time.time() - t0:.0f} s" + (f", GPU memory {g['vram_mb']:.0f} MB, {g['temp_c']:.0f} C." if g and g['vram_mb'] else '.'))
            return True
        w = (gpu() or {}).get('power_w')
        if w is not None: watts.append(w)
        time.sleep(1)
    stop(c); say('Stopped: the model took too long to load.'); return False

def stop(c, reason='', extra=None):
    st = load_state(); pid = st.get('pid')
    if pid and pid_alive(pid, c):
        if os.name == 'nt':
            subprocess.run([str(SYS32 / 'taskkill.exe'), '/PID', str(pid), '/T', '/F'], capture_output=True, **NOWIN)
        else:
            try:
                os.kill(pid, 15)
            except OSError:
                pass
        t0 = time.time()
        while time.time() - t0 < 10 and pid_alive(pid, c):
            time.sleep(0.5)
        time.sleep(1)   # let the driver hand the memory back before reading it
        g = gpu() or {}
        loaded = st.get('started_at')
        event({'type': 'unload', 'pid': pid, 'reason': reason or 'asked', 'gone': not pid_alive(pid, c),
               'loaded_s': round(time.time() - loaded) if isinstance(loaded, (int, float)) else None,
               'vram_after_mb': g.get('vram_mb'), 'power_after_w': g.get('power_w'), 'temp_c': g.get('temp_c'), **(extra or {})})
        say('Local model stopped' + (f' ({reason})' if reason else '') +
            (f'. GPU memory now {g["vram_mb"]:.0f} MB.' if g.get('vram_mb') is not None else '.'))
    st = load_state()   # read again: a job may have written its mark, or loaded a new server, while this one closed
    if st.get('pid') in (None, pid):
        save_state({k: v for k, v in st.items() if k not in ('pid', 'started', 'started_at')})

# ------------------------------------------------------------------ the watcher: unloads the model once nothing uses it
def watcher_running(c, pid):
    """True if a watcher for this server looked recently. Read from its own small file, so it never writes state.json."""
    try:
        w = json.loads(WATCH.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return False
    return isinstance(w, dict) and w.get('server_pid') == pid and time.time() - float(w.get('beat') or 0) < 3 * c['watch_poll_s'] + 10

def ensure_watcher(c, pid):
    if watcher_running(c, pid) or os.environ.get('LOCAL_MODEL_NO_WATCHER') == '1':   # the second: for tests only
        return
    me = Path(sys.executable)
    if os.name == 'nt' and me.with_name('pythonw.exe').exists():
        me = me.with_name('pythonw.exe')   # no console window
    try:
        ROOT.mkdir(parents=True, exist_ok=True)
        errs = open(ROOT / 'watcher.log', 'ab')
        kw = {'creationflags': 0x00000200 | 0x08000000} if os.name == 'nt' else {'start_new_session': True}
        subprocess.Popen([str(me), str(Path(__file__).resolve())] + (['--model', MODEL] if MODEL else []) + ['watch', '--pid', str(pid)], stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=errs, cwd=str(ROOT), **kw)
        # mark it as looking now, so a second job in the next second doesn't start another one
        WATCH.write_text(json.dumps({'pid': None, 'server_pid': pid, 'beat': time.time()}), encoding='utf-8')
    except OSError as ex:
        say(f'Could not start the idle watcher ({ex}); run "python local.py stop" when done.')

def watch(c, pid):
    """Runs beside the server, and only while it runs: unloads it once nothing has used it for the idle time."""
    limit, why = hold_policy(c)
    poll = max(1.0, min(float(c['watch_poll_s']), limit / 4))
    idle_w, last_used = [], None
    while True:
        st = load_state()
        if st.get('pid') != pid or not pid_alive(pid, c):
            break   # the server stopped, or a new one has its own watcher
        try:
            WATCH.write_text(json.dumps({'pid': os.getpid(), 'server_pid': pid, 'beat': time.time()}), encoding='utf-8')
        except OSError:
            pass
        if st.get('last_used') != last_used and last_used is not None:
            idle_w = []                        # a job ran: measure the next quiet stretch afresh
            limit, why = hold_policy(c)        # and weigh the hold again with the newest numbers
            poll = max(1.0, min(float(c['watch_poll_s']), limit / 4))
        last_used = st.get('last_used')
        if not is_busy(c, st):
            w = (gpu() or {}).get('power_w')
            if w is not None and time.time() - float(last_used or 0) > 3: idle_w.append(w)   # after the answer's tail
            if time.time() - float(last_used or 0) > limit:
                st = load_state()   # look once more, right before closing it: a job may have just marked itself
                if not is_busy(c, st) and time.time() - float(st.get('last_used') or 0) > limit:
                    stop(c, f'nothing ran for {span(limit)}', {'hold_s': round(limit, 1), 'hold_why': why,
                         'idle_power_w': round(sum(idle_w) / len(idle_w), 1) if idle_w else None})
                    break
        time.sleep(poll)
    try:
        w = json.loads(WATCH.read_text(encoding='utf-8'))
        if w.get('pid') == os.getpid():
            WATCH.unlink()
    except (OSError, ValueError, AttributeError):
        pass

# ------------------------------------------------------------------ jobs (the quality loop itself is in harness.py)
def current_rules(job):
    R = harness.Rules(LOG, job)
    fresh = not (R.dir / 'rules.md').exists()
    version, text = R.current()
    if fresh:
        vp = R.versions()[-1]
        append({'v': 1, 'type': 'rules', 'time': now_iso(), 'job_type': job, 'status': 'adopted', 'rules_version': version,
                'file': str(vp.resolve()), 'sha256': sha256(vp), 'from_jobs': [], 'reason': 'Starting rules, written by Claude'})
    return version, text

def shipped_cases_dir():
    return Path(os.environ.get('LOCAL_MODEL_EVALSET') or Path(__file__).resolve().parent / 'evalset')

def case_dirs():
    return [shipped_cases_dir(), LOG / 'evalset']

def read_inputs(paths, budget_chars):
    parts, recs, used = [], [], 0
    for p in paths:
        p = Path(p).resolve()
        try:
            data = p.read_bytes()
        except OSError as ex:
            sys.exit(f'Could not read {p}: {ex.strerror or ex}')
        text = data.decode('utf-8', errors='replace')
        if used + len(text) > budget_chars:
            sys.exit(f'Too much text for one job ({p.name} would pass the {budget_chars:,}-character budget). Split the job.')
        used += len(text)
        parts.append(text if len(paths) == 1 else f'=== FILE: {p.name} ===\n{text}\n=== END OF {p.name} ===')
        recs.append({'path': str(p), 'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)})
    return '\n\n'.join(parts), recs

class ModelError(Exception):
    pass

def make_ask(c, think):
    """One call to the model. Structured jobs get the JSON shape enforced by llama.cpp's grammar, a low temperature and no
    presence penalty (it would punish the repeated keys JSON needs); a retry runs a little warmer so it doesn't repeat itself."""
    def ask(msgs, schema, max_tokens, attempt):
        busy(True)   # refresh: this process is still using the model
        if schema:
            sampling = {'temperature': 0.3 if attempt == 0 else 0.6, 'top_p': 0.8, 'top_k': 20, 'min_p': 0.0}
        elif think:
            sampling = {'temperature': 1.0, 'top_p': 0.95, 'top_k': 20, 'min_p': 0.0}
        else:
            sampling = {'temperature': 0.7, 'top_p': 0.8, 'top_k': 20, 'min_p': 0.0, 'presence_penalty': 1.5}
        req = {'model': 'local', 'messages': msgs, 'max_tokens': max_tokens, 'stream': False,
               'chat_template_kwargs': {'enable_thinking': bool(think and not schema)}, **sampling}
        if schema:
            req['response_format'] = {'type': 'json_schema', 'json_schema': {'name': 'answer', 'schema': schema, 'strict': True}}
        try:
            r = urllib.request.urlopen(urllib.request.Request(url(c, '/v1/chat/completions'), data=json.dumps(req).encode(),
                                                              headers={'Content-Type': 'application/json'}), timeout=c['answer_timeout_s'])
            resp = json.loads(r.read().decode('utf-8'))
        except (urllib.error.URLError, OSError, ValueError) as ex:
            raise ModelError(f'The local model did not answer: {ex}')
        try:
            ch = resp['choices'][0]
            return (ch['message'].get('content') or ''), ch.get('finish_reason'), (resp.get('usage') or {})
        except (KeyError, IndexError, TypeError, AttributeError):
            raise ModelError('The local model sent back an error instead of an answer: ' + json.dumps(resp)[:300])
    return ask

def ready_model(c):
    busy(True)   # in use from here: the watcher must not unload while this job waits for the load or for the GPU to cool
    if not start(c, quiet=True):
        busy(False); sys.exit(2)
    if not wait_cool(c):
        busy(False); stop(c, 'the GPU stayed hot'); sys.exit('The GPU stayed hot, so the job was not run.')
    why = fit_to_start(c, ours_loaded=True)
    if why:
        busy(False); stop(c, 'laptop not fit'); sys.exit('Stopped:\n- ' + '\n- '.join(why))

def busy(on):
    """Each running process marks itself busy, and refreshes the mark before every call to the model, so a long test run
    or two jobs at once never look idle to the watcher. A mark left by a crash runs out on its own."""
    st = load_state(); now = time.time(); st['last_used'] = now
    marks = st.get('busy') if isinstance(st.get('busy'), dict) else {}
    if on: marks[str(os.getpid())] = now
    else: marks.pop(str(os.getpid()), None)
    st['busy'] = marks; st.pop('busy_since', None)
    save_state(st)

def is_busy(c, st):
    now, limit = time.time(), c['answer_timeout_s'] + 60
    marks = st.get('busy') if isinstance(st.get('busy'), dict) else {}
    old = st.get('busy_since', 0)   # written by the Dec 16 version
    return any(isinstance(t, (int, float)) and now - t < limit for t in [*marks.values(), old if isinstance(old, (int, float)) else 0])

def job_options(a):
    return {k: v for k, v in (('fields', getattr(a, 'fields', None)), ('sum', getattr(a, 'sum', None)), ('labels', getattr(a, 'labels', None))) if v}

def lessons_owed(job=None):
    """Answers Claude fixed or threw out whose lesson isn't in the rules yet (no rules change or 'no change' names them)."""
    covered = set()
    for r in all_lines():
        if r.get('type') in ('rules', 'lesson') and r.get('status', 'adopted') == 'adopted' and isinstance(r.get('from_jobs'), list):
            covered.update(str(x) for x in r['from_jobs'])
    return [p for p in harness.Library(LOG).all() if p.get('result') in ('fixed', 'rejected') and p['id'] not in covered
            and (job is None or p['job_type'] == job)]

def run(c, a):
    if a.job not in JOBS:
        sys.exit('Unknown job type "' + a.job[:40] + '". The job types are:\n' + '\n'.join(f'  {k}: {v["what"]}' for k, v in JOBS.items()))
    if not a.inputs and not a.text:
        sys.exit('Give at least one --in file or --text.')
    owed = lessons_owed(a.job)
    if owed and not a.rules_pending:
        sys.exit(f'{len(owed)} lesson(s) from corrected {a.job} answers are not in its rules yet (jobs ' + ', '.join(p['id'] for p in owed[:5]) +
                 f').\nWrite them first, so this job starts from the corrected rules: python local.py rules {a.job}')
    opts = job_options(a)
    version, rules_text = current_rules(a.job)
    answer_tokens = a.max_tokens or c['max_answer_tokens']
    # about 3.5 characters a token, leaving room for the answer, the rules, up to 9,000 characters of worked examples,
    # and one failed try sent back with its errors on a retry
    budget = int((c['ctx'] - answer_tokens - 1500) * 3.5) - len(a.task) - len(a.text or '') - len(rules_text) - 10000 - harness.RETRY_CHARS - 2000
    if budget <= 0:
        sys.exit(f'Too much for one job: the task, text and a {answer_tokens:,}-token answer don\'t fit the {c["ctx"]:,}-token context. Split the job.')
    body, recs = read_inputs(a.inputs or [], budget)
    if a.text:
        body = (body + '\n\n' if body else '') + a.text
    tiers = route(a.job, MODEL)
    for step, tier in enumerate(tiers):
        use_model(tier); c = cfg()
        ready_model(c)
        t0 = time.time(); busy(True)
        try:
            rec = harness.run_job(a.job, a.task, body, opts, rules_text, harness.Library(LOG), make_ask(c, a.think), answer_tokens)
        except ModelError as ex:
            sys.exit(str(ex))
        finally:
            busy(False)
        secs = round(time.time() - t0, 1)
        jid = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-') + os.urandom(3).hex()
        ans_dir = LOG / 'answers'; ans_dir.mkdir(parents=True, exist_ok=True)
        ans_path, rec_path = ans_dir / f'{jid} {a.job}.md', ans_dir / f'{jid} {a.job}.json'
        flags = rec.get('flags', [])
        head = (f'<!-- local model answer, job {jid}, rules v{version}. Not checked by Claude yet: nobody uses it until Claude has. -->\n')
        ans_path.write_text(head + (rec['rendered'] if not rec['escalated'] else '(no usable answer: the local model failed its own checks three times, so Claude does this job)') + '\n', encoding='utf-8')
        rec_path.write_text(json.dumps({'id': jid, 'job_type': a.job, 'task': a.task, 'options': opts, 'rules_version': version,
                                        'input': body, 'answer': rec['answer'], 'tries': rec['tries'], 'flags': flags,
                                        'examples': rec['examples'], 'escalated': rec['escalated']}, ensure_ascii=False, indent=1), encoding='utf-8')
        g = gpu() or {}
        line = {'v': 1, 'type': 'job', 'id': jid, 'time': now_iso(), 'agent': 'local.py', 'model': c['model_name'], 'tier': tier or 'main',
                'model_file': Path(c['model_file']).name, 'job': a.job, 'task': a.task[:500], 'inputs': recs,
                'answer': str(ans_path.resolve()), 'answer_sha256': sha256(ans_path), 'record': str(rec_path.resolve()), 'seconds': secs,
                'tokens_in': rec['tokens_in'], 'tokens_out': rec['tokens_out'], 'thinking': bool(a.think and not JOBS[a.job]['schema']),
                'finish': (rec['tries'][-1] if rec['tries'] else {}).get('finish'),
                'harness': {'rules_version': version, 'examples': rec['examples'], 'tries': len(rec['tries']),
                            'own_checks': 'failed' if rec['escalated'] else 'passed', 'flags': len(flags), 'escalated': rec['escalated']},
                'gpu': {'vram_mb': g.get('vram_mb'), 'temp_c': g.get('temp_c')}}
        if rec['escalated'] and a.job == 'text':
            line['harness']['own_checks'] = 'empty answer'
        if owed:   # run with --rules-pending: the log says which lessons this job did not have yet
            line['harness']['rules_pending'] = [p['id'] for p in owed]
        if step:
            line['stepped_up_from'] = tiers[step - 1] or 'main'
        nxt = tiers[step + 1] if rec['escalated'] and step + 1 < len(tiers) else False
        if nxt is not False:   # nothing to check: the next model does this job
            line['stepped_up_to'] = nxt or 'main'
        append(line)
        if nxt is not False:
            say(f'Job {jid} ({a.job}): {c["model_name"]} failed its own checks {len(rec["tries"])} times, so it steps up to '
                f'{CATALOG[nxt]["name"] if nxt else "the main model"}.')
            continue
        break
    if rec['escalated']:
        say(f'Job {jid} ({a.job}): the local model failed its own checks {len(rec["tries"])} times. Claude does this one.')
        for t in rec['tries']:
            for e in t['errors'][:4]:
                say('  - ' + e)
        say(f'Record it once Claude has done it: python local.py check {jid} rejected --corrected FILE --note "..."')
        if a.last: stop(c, 'batch finished')
        sys.exit(3)
    lvl = ladder()[0].get(a.job, {}).get('level', 'full checks')
    say(f'Job {jid} ({a.job}, rules v{version}) done in {secs} s, {rec["tokens_out"]} tokens, '
        f'{len(rec["tries"])} tr{"y" if len(rec["tries"]) == 1 else "ies"}' + (f', {len(rec["examples"])} worked example(s) from earlier corrections' if rec['examples'] else '') + '.')
    say(f'Answer: {ans_path}')
    say('REVIEW GATE: Claude checks this answer before anyone uses it' + (' (spot check allowed for this job type).' if lvl == 'spot checks' and not flags else '.'))
    if flags:
        say(f'Look closely at these {len(flags)} point(s) first:')
        for f in flags:
            say('  - ' + f)
    say(f'Then record it: python local.py check {jid} passed   (or fixed/rejected --corrected FILE --note "what was wrong and why")\n')
    say(rec['rendered'])
    if a.last:
        stop(c, 'batch finished')

# ------------------------------------------------------------------ the router: each job starts on the cheapest model that has earned it
TIERS = ['qwen3.5-9b', None]   # cheapest first; None is the main model, the strongest local one. Past it, Claude does the job.
EARN_OF, EARN_PASSES = 10, 9    # a cheaper model starts a job type once it passed 9 of its last 10 runs of it

def track_record(job, tier):
    """The runs of one job type on one model under the rules in force, oldest first, True for a pass. Every run of every
    test case counts; a real job counts once Claude has checked it (passed is a pass, fixed or rejected is not), and a job
    the model gave up on counts as a fail at once."""
    version, who = current_rules(job)[0], tier or 'main'
    lines = list(all_lines())
    checks = {r['job']: r.get('result') for r in lines if r.get('type') == 'check' and isinstance(r.get('job'), str)}
    runs = []
    for r in lines:
        h = r.get('harness') if isinstance(r.get('harness'), dict) else {}
        if r.get('type') == 'eval' and r.get('job_type') == job and r.get('rules_version') == version and (r.get('model') or 'main') == who:
            for v in (r.get('cases') or {}).values():
                if not isinstance(v, list) or not v:
                    continue
                n = v[3] if len(v) > 3 and isinstance(v[3], int) and v[3] > 0 else 1
                p = v[2] if len(v) > 3 and isinstance(v[2], int) else (n if v[0] else 0)
                runs += [True] * min(p, n) + [False] * max(n - p, 0)
        elif r.get('type') == 'job' and r.get('job') == job and (r.get('tier') or 'main') == who and h.get('rules_version') == version:
            if h.get('escalated'):
                runs.append(False)
            elif checks.get(r.get('id')):
                runs.append(checks[r['id']] == 'passed')
    return runs

def route(job, chosen=None):
    """The models a job tries, cheapest first: where it starts, then the stronger ones it steps up to when it fails its own
    checks. With --model it starts on that one."""
    if chosen:
        return [chosen, None]
    fetched = read_lock()
    for i, t in enumerate(TIERS[:-1]):
        rec = track_record(job, t)[-EARN_OF:]
        if t in fetched and len(rec) == EARN_OF and sum(rec) >= EARN_PASSES:
            return TIERS[i:]
    return [None]

def route_cmd():
    fetched = read_lock()
    for j in JOBS:
        start, parts = route(j)[0], []
        for t in TIERS[:-1]:
            rec = track_record(j, t)[-EARN_OF:]
            parts.append(f'{CATALOG[t]["name"]}: ' + ('not fetched' if t not in fetched else
                         f'{sum(rec)} of its last {len(rec)} runs passed' if rec else 'not tested yet'))
        say(f'{j}: starts on {CATALOG[start]["name"] if start else "the main model"} (' + '; '.join(parts) + ')')
    say(f'A cheaper model starts a job type once it passed {EARN_PASSES} of its last {EARN_OF} runs of it under the rules in force '
        '(test runs and jobs Claude checked). A job that fails its own checks steps up a model; past the main model, Claude does it.')

def append(line):
    LOG.mkdir(parents=True, exist_ok=True)
    path = LOG / f"jobs-{datetime.now(timezone.utc):%Y-%m}.jsonl"
    with open(path, 'a', encoding='utf-8') as fh:
        fh.write(json.dumps(line, ensure_ascii=False) + '\n')

def all_lines():
    for p in sorted(LOG.glob('jobs-*.jsonl')):
        for ln in p.read_text(encoding='utf-8', errors='replace').splitlines():
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            if isinstance(r, dict):
                yield r

def load_record(job_line):
    p = job_line.get('record')
    if not p:
        return None
    try:
        r = json.loads(Path(p).read_text(encoding='utf-8'))
        return r if isinstance(r, dict) else None
    except (OSError, ValueError):
        return None

def check(a):
    jobs = {r['id']: r for r in all_lines() if r.get('type') == 'job' and r.get('id')}
    if a.job_id not in jobs:
        sys.exit(f'No job {a.job_id} in the log.')
    j = jobs[a.job_id]; rec = load_record(j)
    jt = j.get('job')
    gold = None
    if a.result in ('fixed', 'rejected'):
        if not a.note or len(a.note.strip()) < 10:
            sys.exit('Say what was wrong and why with --note: that note is the lesson the rules learn from.')
        if rec and not a.corrected:
            sys.exit('Give the answer Claude delivered instead with --corrected FILE, so the next job can learn from it.')
    if a.corrected:
        try:
            raw = Path(a.corrected).read_text(encoding='utf-8-sig')
        except OSError as ex:
            sys.exit(f'Could not read {a.corrected}: {ex.strerror or ex}')
        if rec and JOBS.get(jt, {}).get('schema'):
            try:
                gold = json.loads(raw)
                if not isinstance(gold, dict):
                    raise ValueError('not a JSON object')
                settings = harness.parse_rules(current_rules(jt)[1])['settings']
                errs, _ = JOBS[jt]['check'](gold, rec['input'], rec.get('options') or {}, settings)
            except (ValueError, KeyError, TypeError) as ex:
                sys.exit(f'The corrected answer must be JSON in the {jt} shape (see the job\'s record for one): {ex}')
            if errs:
                sys.exit('The corrected answer breaks the checks it will be used to teach:\n- ' + '\n- '.join(errs))
        else:
            gold = raw
    elif a.result == 'passed' and rec and not rec.get('escalated'):
        gold = rec.get('answer')
    line = {'v': 1, 'type': 'check', 'job': a.job_id, 'time': now_iso(), 'result': a.result, 'by': 'Claude'}
    if a.note: line['note'] = a.note[:500]
    if a.tag: line['tags'] = a.tag[:8]
    sid = a.session or os.environ.get('CLAUDE_SESSION_ID')
    if sid: line['session'] = sid
    append(line)
    say(f'Recorded: job {a.job_id} {a.result}.')
    if rec and gold is not None and jt in JOBS:
        pair = {'v': 1, 'id': a.job_id, 'time': now_iso(), 'job_type': jt, 'result': a.result, 'task': rec.get('task', ''),
                'options': rec.get('options') or {}, 'input': rec.get('input', ''), 'model_answer': rec.get('answer'), 'gold': gold,
                'note': a.note or '', 'tags': a.tag or [], 'rules_version': rec.get('rules_version')}
        harness.Library(LOG).add(pair)
        if a.result in ('fixed', 'rejected') and JOBS[jt]['grade'] and isinstance(gold, dict):
            d = LOG / 'evalset' / jt; d.mkdir(parents=True, exist_ok=True)
            (d / f'{a.job_id}.json').write_text(json.dumps({'id': a.job_id, 'job_type': jt, 'task': pair['task'], 'options': pair['options'],
                                                             'input': pair['input'], 'gold': gold, 'why': a.note,
                                                             'from': 'Claude\'s correction of job ' + a.job_id}, ensure_ascii=False, indent=1), encoding='utf-8')
            say('Saved as a worked example and as a permanent test case, so this mistake is tested on every future rules change.')
        if a.result in ('fixed', 'rejected'):
            say(f'Lesson owed: write it into the {jt} rules now, before the next {jt} job: python local.py rules {jt}')

# ------------------------------------------------------------------ rules: show, change (tested first), or record that no change is needed
def show_diff(p):
    m, g = p.get('model_answer'), p.get('gold')
    if not isinstance(m, dict) or not isinstance(g, dict):
        return ['    (the local model had no usable answer)'] if m is None else []
    out = []
    for key in g:
        if isinstance(g[key], list) and isinstance(m.get(key), list):
            ms = {json.dumps(x, sort_keys=True) for x in m[key]}; gs = {json.dumps(x, sort_keys=True) for x in g[key]}
            out += [f'    model had:   {x[:160]}' for x in sorted(ms - gs)] + [f'    Claude made: {x[:160]}' for x in sorted(gs - ms)]
        elif m.get(key) != g[key]:
            out += [f'    {key}: model "{str(m.get(key))[:100]}" -> Claude "{str(g[key])[:100]}"']
    return out[:16]

def eval_rules(c, job, rules_text, cases, label, repeat=1, timing=None):
    """Runs each case (repeat times: a case passes only if it passed every time). timing, when given, collects the
    seconds and output tokens of each run, to compare models on speed as well as quality."""
    ask = make_ask(c, False)
    if timing is not None:
        inner = ask
        def ask(msgs, schema, mt, attempt):
            out = inner(msgs, schema, mt, attempt)
            timing['tokens'] = timing.get('tokens', 0) + int((out[2] or {}).get('completion_tokens') or 0)
            return out
    results = {}
    busy(True)
    try:
        for case in cases:
            runs = []
            for _ in range(max(1, repeat)):
                t0 = time.time()
                rec = harness.run_job(job, case['task'], case['input'], case.get('options') or {}, rules_text,
                                      harness.Library(LOG, skip=case['id'], skip_input=case['input']), ask, c['max_answer_tokens'])
                if timing is not None:
                    timing['seconds'] = timing.get('seconds', 0.0) + time.time() - t0; timing['runs'] = timing.get('runs', 0) + 1
                runs.append(harness.grade_case(case, rec))
            okay = all(r[0] for r in runs); why = next((r[1] for r in runs if not r[0]), [])
            results[case['id']] = [okay, why[:3]] + ([sum(1 for r in runs if r[0]), len(runs)] if repeat > 1 else [])
            tally = f' ({sum(1 for r in runs if r[0])} of {len(runs)} runs)' if repeat > 1 else ''
            say(f'  {"pass" if okay else "FAIL"}  {case["id"]}{tally}' + ('' if okay else ': ' + '; '.join(why[:3])))
    except ModelError as ex:
        sys.exit(str(ex))
    finally:
        busy(False)
    passed = sum(1 for v in results.values() if v[0])
    say(f'{label}: {passed} of {len(results)} test cases passed.')
    return results

def last_eval(job, version, model=None):
    """The latest test run of these rules on this model (None: the main model; runs logged before Dec 17 were all on it)."""
    found = None
    for r in all_lines():
        if (r.get('type') == 'eval' and r.get('job_type') == job and r.get('rules_version') == version
                and r.get('model') in ((None, 'main') if model is None else (model,))):
            found = r
    return found

def rules_cmd(c, a):
    if a.job not in JOBS:
        sys.exit('Unknown job type. The job types are: ' + ', '.join(JOBS))
    R = harness.Rules(LOG, a.job)
    version, text = current_rules(a.job)
    owed = lessons_owed(a.job)
    pairs = {p['id']: p for p in harness.Library(LOG).all() if p['job_type'] == a.job}
    if a.no_change or a.set:
        if not a.reason or len(a.reason.strip()) < 10:
            sys.exit('Say why with --reason (it goes in the rules history).')
        bad = [x for x in (a.from_jobs or []) if x not in pairs]
        if bad:
            sys.exit('These jobs have no checked answer of this job type: ' + ', '.join(bad))
    if a.no_change:
        if not a.from_jobs:
            sys.exit('Name the corrected jobs this covers with --from.')
        append({'v': 1, 'type': 'lesson', 'time': now_iso(), 'job_type': a.job, 'changed': False, 'rules_version': version,
                'from_jobs': a.from_jobs, 'reason': a.reason[:500], 'status': 'adopted'})
        say(f'Recorded: the lesson from {", ".join(a.from_jobs)} needs no rules change ({a.reason[:80]}).'); return
    if a.set:
        try:
            new = Path(a.set).read_text(encoding='utf-8-sig')
            harness.parse_rules(new)
        except (OSError, ValueError) as ex:
            sys.exit(f'Not a usable rules file: {ex}')
        missing = [p['id'] for p in owed if p['id'] not in (a.from_jobs or [])]
        if missing:
            say('Note: these lessons are still owed after this change: ' + ', '.join(missing))
        line = {'v': 1, 'type': 'rules', 'time': now_iso(), 'job_type': a.job, 'from_version': version, 'from_jobs': a.from_jobs or [],
                'reason': a.reason[:500]}
        if a.no_eval:
            line['eval'] = {'skipped': a.no_eval[:300]}
        else:
            cases = harness.load_cases(case_dirs(), a.job)
            if not cases:
                sys.exit(f'There are no test cases for {a.job} yet, so the change can\'t be tested. Use --no-eval "why" to adopt it untested.')
            ready_model(c)
            prev = last_eval(a.job, version)
            before = dict((prev or {}).get('cases') or {})
            todo = [cs for cs in cases if cs['id'] not in before]
            if todo:
                say(f'Testing the rules in force (v{version}) on {len(todo)} case(s) it has not been tested on:')
                before.update(eval_rules(c, a.job, text, todo, f'v{version}'))
                append({'v': 1, 'type': 'eval', 'time': now_iso(), 'job_type': a.job, 'rules_version': version,
                        'passed': sum(1 for v in before.values() if v[0]), 'total': len(before), 'cases': before})
            say('Testing the new rules on every case:')
            after = eval_rules(c, a.job, new, cases, 'new rules')
            worse = [k for k, v in after.items() if not v[0] and before.get(k, [False])[0]]
            fixed = [k for k in (a.from_jobs or []) if after.get(k, [False])[0]]
            line['eval'] = {'passed': sum(1 for v in after.values() if v[0]), 'total': len(after),
                            'before': sum(1 for k, v in before.items() if v[0] and k in after), 'worse': worse, 'now_passing_from_lessons': fixed}
            if worse or line['eval']['passed'] < line['eval']['before']:
                d = R.dir / 'refused'; d.mkdir(parents=True, exist_ok=True)
                kept = d / f'{datetime.now(timezone.utc):%Y-%m-%d %H%M%S} refused.md'
                kept.write_text(new, encoding='utf-8')
                append(dict(line, status='refused', file=str(kept.resolve()), cases=after))
                sys.exit(f'Not adopted: {len(worse)} case(s) that passed before now fail ({", ".join(worse[:6])}). '
                         f'The rules stay at v{version}. The refused version is kept at {kept}.')
        nv, vp = R.adopt(new)
        line.update(status='adopted', rules_version=nv, file=str(vp.resolve()), sha256=sha256(vp))
        append(line)
        if not a.no_eval:
            append({'v': 1, 'type': 'eval', 'time': now_iso(), 'job_type': a.job, 'rules_version': nv,
                    'passed': line['eval']['passed'], 'total': line['eval']['total'], 'cases': after})
        say(f'Adopted: {a.job} rules are now v{nv} ({vp.name}). The next {a.job} job starts from them.')
        return
    say(f'{a.job} rules v{version}: {R.dir / "rules.md"}  ({len(R.versions())} version(s) kept in {R.dir / "versions"})')
    say('')
    say(re.sub(r'\s*<!-- version \d+ -->\s*$', '', text))
    say('')
    if not owed:
        say('No lessons owed.'); return
    say(f'{len(owed)} lesson(s) owed. For each: what the local model did, what Claude made of it, and why:')
    for p in owed:
        say(f'- job {p["id"]} ({p["result"]}, rules v{p.get("rules_version")}): {p.get("note", "")}')
        for ln in show_diff(p):
            say(ln)
    say('\nWrite the lesson into a copy of rules.md (under "## Lessons", and adjust the instructions or check settings if needed), then:')
    say(f'  python local.py rules {a.job} --set NEW_RULES.md --from {" ".join(p["id"] for p in owed)} --reason "what changed and why"')
    say(f'If no rule should change (a one-off), say so instead: python local.py rules {a.job} --no-change --from ID --reason "why"')

def eval_cmd(c, a):
    jobs = [a.job] if a.job else [j for j in JOBS if JOBS[j]['grade']]
    if a.job and a.job not in JOBS:
        sys.exit('Unknown job type. The job types are: ' + ', '.join(JOBS))
    todo = [(j, harness.load_cases(case_dirs(), j)) for j in jobs]
    todo = [(j, cs) for j, cs in todo if cs]
    if not todo:
        sys.exit('No test cases found.')
    ready_model(c)
    who = MODEL or 'main'; sums = [0, 0, 0.0, 0, 0]   # passed, total, seconds, output tokens, runs
    for j, cs in todo:
        version, text = current_rules(j)
        say(f'{j} (rules v{version}) on {c["model_name"]}, {len(cs)} case(s)' + (f', each {a.repeat} times' if a.repeat > 1 else '') + ':')
        tm = {}
        res = eval_rules(c, j, text, cs, f'{j} v{version}', a.repeat, tm)
        p = sum(1 for v in res.values() if v[0])
        sums[0] += p; sums[1] += len(res); sums[2] += tm.get('seconds', 0); sums[3] += tm.get('tokens', 0); sums[4] += tm.get('runs', 0)
        append({'v': 1, 'type': 'eval', 'time': now_iso(), 'job_type': j, 'rules_version': version, 'model': who,
                'model_name': c['model_name'], 'repeat': a.repeat, 'passed': p, 'total': len(res), 'cases': res,
                'seconds': round(tm.get('seconds', 0), 1), 'output_tokens': tm.get('tokens', 0)})
    if sums[4]:
        say(f'All job types on {c["model_name"]}: {sums[0]} of {sums[1]} cases passed; {sums[2] / sums[4]:.1f} s per run on average, '
            f'{sums[3] / max(sums[2], 0.001):.0f} output tokens per second.')
    if a.last:
        stop(c, 'tests finished')

# ------------------------------------------------------------------ smoke tests for the specialist models, and speech to text
SMOKE_DIR = Path(__file__).resolve().parent / 'smoke'

def post(c, path, body, timeout=300):
    req = urllib.request.Request(url(c, path), data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode('utf-8'))

def whisper_paths(c):
    got = read_lock().get('whisper-large-v3-turbo') or {}
    if not got.get('program') or not got.get('files'):
        sys.exit('whisper-large-v3-turbo is not fetched yet: python local.py fetch whisper-large-v3-turbo')
    return got['program']['path'], got['files'][0]['path']

def transcribe(c, audio, extra=()):
    exe, model = whisper_paths(c)
    t0 = time.time()
    # the CUDA runtime files that came with llama.cpp sit beside llama-server; whisper.cpp can use the same ones
    env = dict(os.environ, PATH=os.pathsep.join([str(Path(exe).parent), str((ROOT / c['server']).parent), os.environ.get('PATH', '')]))
    r = subprocess.run([exe, '-m', model, '-f', str(audio), '-nt', '-np', *extra], capture_output=True, text=True,
                       encoding='utf-8', errors='replace', timeout=3600, cwd=str(Path(exe).parent), env=env, **NOWIN)
    return r.returncode, r.stdout.strip(), (r.stderr or '')[-600:], time.time() - t0

def smoke_whisper(c):
    """whisper.cpp on two seconds of silence: shows the program, its GPU build and the model file run here."""
    import wave
    wav = ROOT / 'smoke-silence.wav'
    with wave.open(str(wav), 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(b'\0\0' * 32000)
    rc, out, err, secs = transcribe(c, wav)
    say(f'whisper.cpp ran in {secs:.1f} s (exit {rc}).' + ('' if rc == 0 else ' ' + err))
    return rc == 0

def smoke(c):
    """One small known job per model, to show the fetched model loads and does its job here. Unloads afterwards."""
    if not MODEL:
        sys.exit('smoke is for the other models: python local.py --model <name> smoke')
    ready_model(c)
    t0, okay = time.time(), False
    try:
        if '--embedding' in c['extra_args']:
            d = post(c, '/v1/embeddings', {'input': ['The invoice total is 1,250 dollars.', 'The bill comes to $1250.',
                                                     'Bananas are yellow.']})['data']
            v = [x['embedding'] for x in d]
            cos = lambda a, b: sum(x * y for x, y in zip(a, b)) / ((sum(x * x for x in a) ** .5) * (sum(y * y for y in b) ** .5))
            okay = len(v[0]) > 0 and cos(v[0], v[1]) > cos(v[0], v[2])
            say(f'embeddings: {len(v[0])} numbers each; the two invoice lines are closer ({cos(v[0], v[1]):.2f}) than invoice and bananas ({cos(v[0], v[2]):.2f}).')
        elif '--reranking' in c['extra_args']:
            d = post(c, '/v1/rerank', {'query': 'How much is the invoice?', 'top_n': 2,
                                       'documents': ['Bananas are yellow.', 'The invoice total is 1,250 dollars.']})
            top = max(d['results'], key=lambda x: x['relevance_score'])['index']
            okay = top == 1
            say('reranker: the invoice line came first.' if okay else 'reranker: the wrong line came first.')
        else:
            msgs = [{'role': 'user', 'content': 'Reply with the single word: ready'}]
            if '--mmproj' in c['extra_args']:
                import base64
                img = 'data:image/png;base64,' + base64.b64encode((SMOKE_DIR / 'ocr-sample.png').read_bytes()).decode()
                ocr = c['model_name'].startswith('PaddleOCR')
                msgs = [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': img}},
                                                     {'type': 'text', 'text': 'OCR:' if ocr else 'Copy the text in this image exactly.'}]}]
            d = post(c, '/v1/chat/completions', {'model': 'local', 'messages': msgs, 'max_tokens': 200, 'temperature': 0,
                                                 'chat_template_kwargs': {'enable_thinking': False}})
            text = d['choices'][0]['message'].get('content') or ''
            okay = ('4217' in text and '1,250' in text) if '--mmproj' in c['extra_args'] else 'ready' in text.lower()
            say(f'answer: {text.strip()[:160]!r}')
    except (urllib.error.URLError, OSError, ValueError, KeyError, IndexError) as ex:
        say(f'the model did not answer as expected: {ex}')
    finally:
        busy(False); stop(c, 'smoke test finished')
    say(f'{c["model_name"]}: {"PASS" if okay else "FAIL"} in {time.time() - t0:.1f} s.')
    return okay

# ------------------------------------------------------------------ the trust ladder and the scoreboard
# full checks until a job type earns spot checks; one failure sends it back; two in a row and Claude does it.
# A job type earns spot checks only with 20 passes in a row AND a clean test run of the rules in force AND no lesson owed.
SPOT_AFTER = 20

def ladder():
    def when(r):   # the log is an open format: a line with no time, or a time that doesn't parse, is left out
        try:
            return datetime.fromisoformat(str(r.get('time')).replace('Z', '+00:00'))
        except ValueError:
            return None
    lines = [r for r in all_lines() if isinstance(r.get('time'), str) and when(r)]
    jobs = {r['id']: r for r in lines if r.get('type') == 'job' and isinstance(r.get('id'), str)}
    checks = {}
    for r in lines:
        if r.get('type') == 'check' and r.get('job'):
            checks[r['job']] = r      # newest check wins
    by_type = {}
    for jid, j in sorted(jobs.items(), key=lambda kv: str(kv[1].get('time'))):
        res = checks.get(jid, {}).get('result')
        if res:
            by_type.setdefault(j.get('job'), []).append(res)
    owed = Counter(p['job_type'] for p in lessons_owed())
    out = {}
    for t, rs in by_type.items():
        streak = 0
        for r in reversed(rs):
            if r == 'passed': streak += 1
            else: break
        fails_in_row = 0
        for r in reversed(rs):
            if r == 'rejected': fails_in_row += 1
            else: break
        level, why = 'full checks', ''
        if fails_in_row >= 2:
            level = 'Claude does it'
        elif streak >= SPOT_AFTER:
            ver = current_rules(t)[0] if t in JOBS else None
            ev = last_eval(t, ver) if ver else None
            if t not in JOBS or not JOBS[t]['grade']:
                why = 'no automatic checks for this job type'
            elif owed.get(t):
                why = 'a lesson is owed'
            elif not ev or ev.get('total', 0) < 3 or ev.get('passed') != ev.get('total'):
                why = f'needs a clean test run of rules v{ver}'
            else:
                level = 'spot checks'
        out[t] = {'jobs': len(rs), 'passed in a row': streak, 'level': level, 'held back': why,
                  'passed': rs.count('passed'), 'fixed': rs.count('fixed'), 'rejected': rs.count('rejected')}
    unchecked = [jid for jid, j in jobs.items() if jid not in checks and not j.get('stepped_up_to')]
    return out, unchecked

def stats(a):
    out, unchecked = ladder()
    if a.json:
        print(json.dumps({'job_types': out, 'unchecked': unchecked, 'server': server_summary(cfg())}, indent=1)); return
    if not out and not unchecked:
        say('No jobs yet.'); return
    for t, s in sorted(out.items()):
        say(f"{t}: {s['level']}" + (f" ({s['held back']})" if s['held back'] else '') +
            f" ({s['jobs']} checked: {s['passed']} passed, {s['fixed']} fixed, {s['rejected']} rejected; {s['passed in a row']} passed in a row)")
    if unchecked:
        say(f'{len(unchecked)} job(s) not checked yet: ' + ', '.join(unchecked[-10:]))
    s = server_summary(cfg())
    if s: say(s)

def board(a):
    """Quality over time for each job type: rules versions, test runs, and how often Claude could pass the first answer."""
    def when(r):   # the log is an open format: a line with no time, or a time that doesn't parse, is left out
        try:
            return datetime.fromisoformat(str(r.get('time')).replace('Z', '+00:00'))
        except ValueError:
            return None
    lines = [r for r in all_lines() if isinstance(r.get('time'), str) and when(r)]
    jobs = {r['id']: r for r in lines if r.get('type') == 'job' and isinstance(r.get('id'), str)}
    checks = {}
    for r in lines:
        if r.get('type') == 'check' and r.get('job'):
            checks[r['job']] = r
    lad, _ = ladder()
    owed = Counter(p['job_type'] for p in lessons_owed())
    out = {}
    for t in JOBS:
        weeks = {}
        for jid, j in jobs.items():
            res = checks.get(jid, {}).get('result')
            if j.get('job') == t and res in ('passed', 'fixed', 'rejected'):
                wk = when(j).strftime('%G-W%V')
                w = weeks.setdefault(wk, {'checked': 0, 'passed': 0, 'fixed': 0, 'rejected': 0})
                w['checked'] += 1; w[res] += 1
        changes = [{'time': r['time'], 'version': r.get('rules_version'), 'reason': r.get('reason'), 'from_jobs': r.get('from_jobs'),
                    'status': r.get('status'), 'eval': r.get('eval')} for r in lines if r.get('type') == 'rules' and r.get('job_type') == t]
        evals = [{'time': r['time'], 'version': r.get('rules_version'), 'passed': r.get('passed'), 'total': r.get('total'),
                  'model': r.get('model') or 'main'}
                 for r in lines if r.get('type') == 'eval' and r.get('job_type') == t]
        if not weeks and not changes and not evals:
            continue
        out[t] = {'rules_version': current_rules(t)[0],
                  'level': lad.get(t, {}).get('level', 'full checks'), 'lessons_owed': owed.get(t, 0),
                  'weeks': dict(sorted(weeks.items())), 'rule_changes': changes, 'test_runs': evals}
    LOG.mkdir(parents=True, exist_ok=True)
    (LOG / 'scoreboard.json').write_text(json.dumps({'made': now_iso(), 'job_types': out}, indent=1), encoding='utf-8')
    if a.json:
        print(json.dumps(out, indent=1)); return
    if not out:
        say('No jobs yet.'); return
    for t, s in out.items():
        say(f'{t}: rules v{s["rules_version"]}, {s["level"]}' + (f', {s["lessons_owed"]} lesson(s) owed' if s['lessons_owed'] else ''))
        for wk, w in s['weeks'].items():
            say(f'  {wk}: {w["passed"]}/{w["checked"]} passed as written ({round(100 * w["passed"] / w["checked"])}%), {w["fixed"]} fixed, {w["rejected"]} redone by Claude')
        for e in s['test_runs'][-5:]:
            say(f'  test run {e["time"][:10]}: rules v{e["version"]} passed {e["passed"]} of {e["total"]}')
        for ch in s['rule_changes'][-5:]:
            say(f'  rules {ch["status"]} {ch["time"][:10]}' + (f' -> v{ch["version"]}' if ch.get('version') else '') + f': {str(ch["reason"])[:90]}')

def export_training(a):
    """Every checked answer as a chat example (system rules, task and source, the answer Claude accepted or wrote), in the
    common JSONL shape fine-tuning tools read. Writing the file needs nothing installed; training is a separate, later step."""
    out = Path(a.out)
    n = 0
    with open(out, 'w', encoding='utf-8') as fh:
        for p in harness.Library(LOG).all():
            if a.job and p['job_type'] != a.job:
                continue
            if p['job_type'] not in JOBS or p.get('result') not in ('passed', 'fixed', 'rejected'):
                continue
            system, _ = harness.system_prompt(p['job_type'], current_rules(p['job_type'])[1], p.get('options') or {})
            opt = ''.join(f'\n{k.capitalize()}: {v}' for k, v in (p.get('options') or {}).items() if v)
            gold = p['gold'] if isinstance(p['gold'], str) else json.dumps(p['gold'], ensure_ascii=False)
            fh.write(json.dumps({'messages': [{'role': 'system', 'content': system},
                                              {'role': 'user', 'content': f'Task: {p["task"]}{opt}\n\n=== SOURCE ===\n{p["input"]}\n=== END ==='},
                                              {'role': 'assistant', 'content': gold}],
                                 'job_type': p['job_type'], 'result': p['result'], 'id': p['id']}, ensure_ascii=False) + '\n')
            n += 1
    say(f'Wrote {n} example(s) to {out}.')

def idle(c):
    st = load_state()
    if is_busy(c, st):
        return   # a job or a test run is using the model
    if pid_alive(st.get('pid'), c) and time.time() - float(st.get('last_used') or 0) > idle_limit_s(c):
        stop(c, f'nothing ran for {span(idle_limit_s(c))}')

def status(c):
    st = load_state(); pid = st.get('pid'); g = gpu()
    if pid_alive(pid, c):
        quiet = time.time() - float(st.get('last_used') or 0)
        say(f'Loaded (pid {pid}), last used {span(quiet)} ago; it unloads after {span(idle_limit_s(c))} without use' +
            ('' if watcher_running(c, pid) else ' once a job runs (no watcher is running now)') + '.')
        if is_busy(c, st): say('A job is using it now.')
    else:
        say('Off: no local model is loaded.')
    T, why = hold_policy(c)
    say(f'Hold after a job: {span(T)} ({why}).')
    if g and g.get('vram_mb') is not None:
        say(f"GPU memory {g['vram_mb']:.0f} of {g['vram_total_mb']:.0f} MB, {g['temp_c']:.0f} C.")
    s = server_summary(c)
    if s: say(s)

def server_summary(c):
    ev = events()
    loads = [e for e in ev if e.get('type') == 'load' and isinstance(e.get('seconds'), (int, float))]
    unl = [e for e in ev if e.get('type') == 'unload']
    if not loads and not unl:
        return ''
    out = []
    if loads:
        avg = sum(e['seconds'] for e in loads) / len(loads)
        out.append(f"{len(loads)} load(s), {avg:.0f} s on average to load (last {loads[-1]['seconds']:.0f} s)")
    auto = [e for e in unl if str(e.get('reason', '')).startswith('nothing ran')]
    if unl:
        out.append(f'{len(unl)} unload(s), {len(auto)} of them on their own after the idle time')
        after = [e['vram_after_mb'] for e in unl if isinstance(e.get('vram_after_mb'), (int, float))]
        if after: out.append(f'GPU memory after the last unload {after[-1]:.0f} MB')
    return 'Local model: ' + '; '.join(out) + '.'

def doctor(c, deep):
    ok = True
    def line(good, text):
        nonlocal ok
        ok = ok and good
        say(('ok    ' if good else 'FIX   ') + text)
    server = ROOT / c['server']
    line(server.exists(), f'llama-server at {server}')
    if server.exists():
        h = subprocess.run([str(server), '--help'], capture_output=True, text=True, timeout=60)
        txt = h.stdout + h.stderr
        for flag in ('--load-mode', '--lazy-mode', '-ot', '--flash-attn', '--no-webui'):
            line(flag in txt, f'llama-server knows {flag}')
        v = subprocess.run([str(server), '--version'], capture_output=True, text=True, timeout=60)
        say('      ' + ((v.stdout + v.stderr).strip().splitlines() or ['(no version)'])[-1])
    if os.name == 'nt' and server.exists():
        # the CUDA build is two zips; without the second one llama-server quietly runs on the CPU
        for pat, what in (('ggml-cuda*.dll', 'the CUDA backend'), ('cudart64_*.dll', 'the CUDA runtime')):
            line(any(server.parent.glob(pat)), f'{what} ({pat}) beside llama-server')
    mdir = (ROOT / c['model_file']).parent
    for name, want in c['model_sha256'].items():
        p = mdir / name
        if not p.exists():
            line(False, f'model part {name} missing'); continue
        if deep:
            got = sha256(p)
            line(got == want, f'model part {name} fingerprint ' + ('matches' if got == want else f'is {got}, expected {want}'))
        else:
            line(True, f'model part {name} present ({p.stat().st_size / 1e9:.1f} GB); run "doctor --deep" to check its fingerprint')
    g = gpu()
    line(g is not None, 'nvidia-smi readable' + (f": {g['vram_mb']:.0f}/{g['vram_total_mb']:.0f} MB used, {g['temp_c']:.0f} C" if g and g['vram_mb'] is not None else ''))
    ac = on_ac_power()
    line(ac is not False, 'on the charger' if ac else 'on battery' if ac is False else 'power state unknown')
    line(c['host'] == '127.0.0.1', 'server bound to 127.0.0.1 only')
    say('All good.' if ok else 'Something needs fixing (lines marked FIX).')
    return ok

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', choices=list(CATALOG), help='use one of the other models instead of the main one (see: models)')
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('start'); sub.add_parser('stop'); sub.add_parser('idle'); sub.add_parser('status')
    w = sub.add_parser('watch', help=argparse.SUPPRESS); w.add_argument('--pid', type=int, required=True)
    d = sub.add_parser('doctor'); d.add_argument('--deep', action='store_true', help='also fingerprint the model files (slow)')
    r = sub.add_parser('run')
    r.add_argument('--job', required=True, help='job type: ' + ', '.join(JOBS))
    r.add_argument('--task', required=True, help='what to do, in a sentence or two')
    r.add_argument('--in', dest='inputs', nargs='*', help='input files (text)')
    r.add_argument('--text', help='inline text instead of, or besides, files')
    r.add_argument('--fields', help='extract: the fields to copy for each row, comma-separated')
    r.add_argument('--sum', help='extract: a field local.py adds up itself (the model never does arithmetic)')
    r.add_argument('--labels', help='classify: the allowed labels, comma-separated')
    r.add_argument('--think', action='store_true', help='text jobs only: let the model reason first (slower)')
    r.add_argument('--max-tokens', type=int)
    r.add_argument('--rules-pending', action='store_true', help='run although a lesson is owed (logged; avoid)')
    r.add_argument('--last', action='store_true', help='last job of the batch: unload the model afterwards')
    k = sub.add_parser('check'); k.add_argument('job_id'); k.add_argument('result', choices=['passed', 'fixed', 'rejected'])
    k.add_argument('--note', help='for fixed or rejected: what was wrong and why (the lesson)')
    k.add_argument('--corrected', help='for fixed or rejected: the answer Claude delivered instead (JSON for checked job types)')
    k.add_argument('--tag', action='append', help='a short label for the kind of mistake, e.g. decision-vs-info (repeatable)')
    k.add_argument('--session')
    s = sub.add_parser('stats'); s.add_argument('--json', action='store_true')
    ru = sub.add_parser('rules', help='show a job type\'s rules and the lessons owed, or change them')
    ru.add_argument('job'); ru.add_argument('--set', help='a new rules file to adopt (tested on every case first)')
    ru.add_argument('--from', dest='from_jobs', nargs='*', help='the corrected jobs whose lessons this covers')
    ru.add_argument('--reason', help='what changed and why'); ru.add_argument('--no-eval', help='adopt without testing, and why (logged)')
    ru.add_argument('--no-change', action='store_true', help='record that a lesson needs no rules change')
    e = sub.add_parser('eval', help='run the test cases'); e.add_argument('--job'); e.add_argument('--last', action='store_true')
    e.add_argument('--repeat', type=int, default=1, help='run each case this many times (it passes only if it passes every time)')
    f = sub.add_parser('fetch', help='download other models, each checked against its SHA-256'); f.add_argument('names', nargs='*', help='model names, or all')
    sub.add_parser('route', help='which model each job type starts on, and why')
    sub.add_parser('models', help='the other models: what each is for and whether it is fetched')
    sub.add_parser('smoke', help='with --model: one small known job, to show the model works here')
    tr = sub.add_parser('transcribe', help='speech to text with whisper.cpp'); tr.add_argument('audio')
    b = sub.add_parser('board', help='quality over time for each job type'); b.add_argument('--json', action='store_true')
    x = sub.add_parser('export-training', help='checked answers as fine-tuning examples (JSONL)')
    x.add_argument('--out', required=True); x.add_argument('--job')
    a = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding='utf-8', errors='replace')
        except (AttributeError, ValueError):
            pass
    if a.cmd in ('fetch', 'models'):
        c = cfg()
        if a.cmd == 'models': models_cmd(c); return
        sys.exit(0 if fetch(c, a.names) else 1)
    if a.cmd == 'route':
        route_cmd(); return
    if a.model == 'whisper-large-v3-turbo' and a.cmd not in ('smoke',):
        sys.exit('whisper-large-v3-turbo has no server; use: python local.py transcribe <audio file>')
    if a.cmd == 'transcribe':
        rc, out, err, secs = transcribe(cfg(), a.audio); say(out if rc == 0 else f'whisper.cpp failed (exit {rc}): {err}'); sys.exit(rc)
    if a.model == 'whisper-large-v3-turbo':
        sys.exit(0 if smoke_whisper(cfg()) else 1)
    if a.model and a.cmd in ('rules', 'check', 'export-training'):
        sys.exit('Rules and checks are shared by every model, so they take no --model.')
    if a.model and a.cmd == 'run' and a.model not in TIERS:
        sys.exit(f'{a.model} does not do text jobs. Leave --model out and the router picks, or start on: ' + ', '.join(t for t in TIERS if t))
    use_model(a.model)
    c = cfg()
    if a.cmd == 'smoke': sys.exit(0 if smoke(c) else 1)
    if a.cmd == 'start': sys.exit(0 if start(c) else 2)
    if a.cmd == 'stop': stop(c, 'asked')
    if a.cmd == 'idle': idle(c)
    if a.cmd == 'status': status(c)
    if a.cmd == 'watch': watch(c, a.pid)
    if a.cmd == 'doctor': sys.exit(0 if doctor(c, a.deep) else 1)
    if a.cmd == 'run': run(c, a)
    if a.cmd == 'check': check(a)
    if a.cmd == 'stats': stats(a)
    if a.cmd == 'rules': rules_cmd(c, a)
    if a.cmd == 'eval': eval_cmd(c, a)
    if a.cmd == 'board': board(a)
    if a.cmd == 'export-training': export_training(a)

if __name__ == '__main__':
    main()
