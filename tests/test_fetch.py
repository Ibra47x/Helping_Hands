"""Tests for local.py fetch, models, smoke and the one-big-model rule, with a stand-in Hugging Face, GitHub and llama-server.
usage: python tests/test_fetch.py"""
import hashlib, io, json, os, shutil, subprocess, sys, tempfile, textwrap, threading, zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
HERE = os.path.dirname(os.path.abspath(__file__)); LOCAL = os.path.join(HERE, '..', 'local.py')
T = tempfile.mkdtemp(prefix='fetch-'); ROOT = os.path.join(T, 'Local model'); LOG = os.path.join(T, 'log'); BIN = os.path.join(T, 'bin'); BIG = os.path.join(T, 'big')
for d in (ROOT, LOG, BIN, os.path.join(ROOT, 'llama.cpp')): os.makedirs(d, exist_ok=True)
main_dir = os.path.join(BIG, 'models', 'Qwen4-35B-A3B'); os.makedirs(main_dir)
main_file = os.path.join(main_dir, 'main.gguf'); open(main_file, 'wb').write(b'main')
json.dump({'model_file': main_file, 'model_sha256': {'main.gguf': hashlib.sha256(b'main').hexdigest()}, 'port': 18190, 'load_timeout_s': 20},
          open(os.path.join(ROOT, 'config.json'), 'w'))
SHA = 'c0ffee' * 6 + 'abcd'
def blob(tag, n=300000): return (tag.encode() * (n // len(tag) + 1))[:n]
REPOS = {
    'ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF': {'qwen3-reranker-0.6b-q8_0.gguf': blob('rerank')},
    'Qwen/Qwen3-Embedding-0.6B-GGUF': {'Qwen3-Embedding-0.6B-Q8_0.gguf': blob('embed'), 'Qwen3-Embedding-0.6B-f16.gguf': blob('embed16')},
    'bartowski/granite-4.2-8b-GGUF': {'granite-4.2-8b-Q4_K_M.gguf': blob('granite')},
    'unsloth/Qwen3.5-9B-GGUF': {'Qwen3.5-9B-Q4_K_M.gguf': blob('q4'), 'Qwen3.5-9B-Q8_0.gguf': blob('q8'), 'mmproj-F16.gguf': blob('mm'),
                                'mmproj-BF16.gguf': blob('mmbf'), 'README.md': None},
    'PaddlePaddle/PaddleOCR-VL-1.6-GGUF': {'PaddleOCR-VL-1.6.gguf': blob('ocr'), 'PaddleOCR-VL-1.6-mmproj.gguf': blob('ocrmm')},
    'ggerganov/whisper.cpp': {'ggml-large-v3-turbo-q8_0.bin': blob('whisper'), 'ggml-tiny.bin': blob('tiny')},
}
CORRUPT = set(); SEEN = []; SLIP = [False]
def make_zip():
    b = io.BytesIO()
    with zipfile.ZipFile(b, 'w') as z:
        z.writestr('Release/whisper-cli', f'#!{sys.executable}\nimport sys; print("[silence]"); sys.exit(0)\n')
        if SLIP[0]: z.writestr('../escaped.txt', 'x')
    return b.getvalue()
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, code, body, ctype='application/json', extra=None):
        self.send_response(code); self.send_header('Content-Type', ctype); self.send_header('Content-Length', str(len(body)))
        for k, v in (extra or {}).items(): self.send_header(k, v)
        self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        p = self.path.split('?')[0]; SEEN.append((p, self.headers.get('Range')))
        if p == '/repos/ggml-org/whisper.cpp/releases':
            z = make_zip()
            return self.send(200, json.dumps([{'tag_name': 'v10.0.0', 'assets': [{'name': 'whisper-bin-x64.zip', 'size': 1, 'digest': 'sha256:00'}]},
                                              {'tag_name': 'v9.9.9-rc', 'prerelease': True, 'assets': []}, {'tag_name': 'v9.9.9', 'assets': [
                {'name': 'whisper-bin-x64.zip', 'size': 1, 'digest': 'sha256:00', 'browser_download_url': 'x'},
                {'name': 'whisper-cublas-12.4.0-bin-x64.zip', 'size': len(z), 'digest': 'sha256:' + hashlib.sha256(z).hexdigest(),
                 'browser_download_url': f'http://127.0.0.1:{PORT}/dl/whisper.zip'}]}]).encode())
        if p == '/dl/whisper.zip':
            return self.send(200, make_zip(), 'application/zip')
        for repo, files in REPOS.items():
            if p == f'/api/models/{repo}':
                return self.send(200, json.dumps({'sha': SHA}).encode())
            if p == f'/api/models/{repo}/tree/{SHA}':
                return self.send(200, json.dumps([{'type': 'file', 'path': n, 'size': len(b or b'x'),
                                                   **({'lfs': {'oid': hashlib.sha256(b).hexdigest(), 'size': len(b)}} if b else {})}
                                                  for n, b in files.items()] + [{'type': 'directory', 'path': 'x'}]).encode())
            for n, b in files.items():
                if p == f'/{repo}/resolve/{SHA}/{n}':
                    data = b[:-10] + b'XXXXXXXXXX' if n in CORRUPT else b
                    rng = self.headers.get('Range')
                    if rng:
                        start = int(rng.split('=')[1].split('-')[0])
                        return self.send(206, data[start:], 'application/octet-stream', {'Content-Range': f'bytes {start}-{len(data) - 1}/{len(data)}'})
                    return self.send(200, data, 'application/octet-stream')
        self.send(404, b'{}')
srv = ThreadingHTTPServer(('127.0.0.1', 0), H); PORT = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()
# stand-in llama-server: health, chat (copies the OCR sample text when given an image), embeddings and rerank
open(os.path.join(ROOT, 'llama.cpp', 'llama-server'), 'w').write(textwrap.dedent(f'''\
    #!{sys.executable}
    import json, sys
    from http.server import BaseHTTPRequestHandler, HTTPServer
    if '--help' in sys.argv: print('--load-mode --lazy-mode -ot --flash-attn --no-webui'); sys.exit(0)
    if '--version' in sys.argv: print('version: stand-in'); sys.exit(0)
    a = sys.argv; port = int(a[a.index('--port') + 1])
    open({json.dumps(os.path.join(T, 'argv-'))} + str(port) + '.json', 'w').write(json.dumps(a))
    class H(BaseHTTPRequestHandler):
        def log_message(self, *x): pass
        def do_GET(self): self.send_response(200); self.end_headers(); self.wfile.write(b'{{}}')
        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            if self.path.endswith('/embeddings'):
                vec = {{'1,250': [1, 0, 0], '$1250': [0.9, 0.1, 0], 'Bananas': [0, 0, 1]}}
                out = {{'data': [{{'embedding': next(v for k, v in vec.items() if k in t)}} for t in req['input']]}}
            elif self.path.endswith('/rerank'):
                out = {{'results': [{{'index': i, 'relevance_score': 0.9 if 'invoice' in d else 0.1}} for i, d in enumerate(req['documents'])]}}
            else:
                img = isinstance(req['messages'][0]['content'], list)
                out = {{'choices': [{{'message': {{'content': 'Invoice 4217\\nTotal due: 1,250.00' if img else 'ready'}}, 'finish_reason': 'stop'}}]}}
            b = json.dumps(out).encode(); self.send_response(200); self.end_headers(); self.wfile.write(b)
    HTTPServer(('127.0.0.1', port), H).serve_forever()
    '''))
os.chmod(os.path.join(ROOT, 'llama.cpp', 'llama-server'), 0o755)
open(os.path.join(BIN, 'nvidia-smi'), 'w').write('#!/bin/sh\necho "300, 24564, 45, 30.0"\n'); os.chmod(os.path.join(BIN, 'nvidia-smi'), 0o755)
env = dict(os.environ, LOCAL_MODEL_NO_WATCHER='1', LOCAL_MODEL_ROOT=ROOT, LOCAL_MODEL_LOG=LOG, PATH=BIN + os.pathsep + os.environ['PATH'],
           LOCAL_MODEL_HF=f'http://127.0.0.1:{PORT}', LOCAL_MODEL_GH=f'http://127.0.0.1:{PORT}')
def lp(*a, e=None):
    r = subprocess.run([sys.executable, LOCAL, *a], capture_output=True, text=True, env=dict(env, **(e or {})), timeout=120)
    return r.returncode, r.stdout + r.stderr
def lock(): return json.load(open(os.path.join(ROOT, 'models.lock.json')))
def gets(name): return [s for s in SEEN if s[0].endswith('/' + name)]
fails = 0
def ok(cond, what):
    global fails
    print(('PASS ' if cond else 'FAIL ') + what); fails += 0 if cond else 1
try:
    rr = os.path.join(BIG, 'models', 'qwen3-reranker-0.6b', 'qwen3-reranker-0.6b-q8_0.gguf')
    rc, out = lp('fetch', 'qwen3-reranker-0.6b')
    L = lock().get('qwen3-reranker-0.6b', {}); f0 = (L.get('files') or [{}])[0]
    ok(rc == 0 and open(rr, 'rb').read() == REPOS['ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF']['qwen3-reranker-0.6b-q8_0.gguf']
       and f0.get('commit') == SHA and f0.get('sha256') == hashlib.sha256(open(rr, 'rb').read()).hexdigest() and 'SHA-256 matches' in out,
       'fetch: the file lands beside the main model, its SHA-256 checked and its exact commit pinned in models.lock.json')
    ok(any(p.endswith(f'/resolve/{SHA}/qwen3-reranker-0.6b-q8_0.gguf') for p, _ in SEEN), 'the download is pinned to the commit, not to a moving branch')
    n = len(gets('qwen3-reranker-0.6b-q8_0.gguf'))
    rc, out = lp('fetch', 'qwen3-reranker-0.6b')
    ok(rc == 0 and 'already here and checked' in out and len(gets('qwen3-reranker-0.6b-q8_0.gguf')) == n, 'fetch again: the checked file is kept, nothing downloads twice')
    full = REPOS['Qwen/Qwen3-Embedding-0.6B-GGUF']['Qwen3-Embedding-0.6B-Q8_0.gguf']
    ed = os.path.join(BIG, 'models', 'qwen3-embedding-0.6b'); os.makedirs(ed)
    open(os.path.join(ed, 'Qwen3-Embedding-0.6B-Q8_0.gguf.part'), 'wb').write(full[:120000])
    rc, out = lp('fetch', 'qwen3-embedding-0.6b')
    ok(rc == 0 and 'resuming' in out and ('/Qwen/Qwen3-Embedding-0.6B-GGUF/resolve/' + SHA + '/Qwen3-Embedding-0.6B-Q8_0.gguf', 'bytes=120000-') in SEEN
       and open(os.path.join(ed, 'Qwen3-Embedding-0.6B-Q8_0.gguf'), 'rb').read() == full, 'an interrupted download picks up where it stopped')
    ok(not os.path.exists(os.path.join(ed, 'Qwen3-Embedding-0.6B-f16.gguf')), 'only the chosen quantization downloads (Q8_0, not f16)')
    CORRUPT.add('granite-4.2-8b-Q4_K_M.gguf')
    rc, out = lp('fetch', 'granite-4.2-8b')
    gd = os.path.join(BIG, 'models', 'granite-4.2-8b')
    ok(rc != 0 and 'CHECKSUM MISMATCH' in out and not os.path.exists(os.path.join(gd, 'granite-4.2-8b-Q4_K_M.gguf'))
       and any('.bad-' in f for f in os.listdir(gd)) and 'granite-4.2-8b' not in lock(), 'a file that fails its checksum is kept aside, never installed or locked')
    CORRUPT.clear()
    rc, out = lp('fetch', 'granite-4.2-8b')
    ok(rc == 0 and 'granite-4.2-8b' in lock() and any('.bad-' in f for f in os.listdir(gd)), 'the next fetch succeeds; the bad copy is still kept')
    rc, out = lp('fetch', 'qwen3.5-9b', 'paddleocr-vl-1.6')
    k9 = {f['kind']: os.path.basename(f['path']) for f in lock()['qwen3.5-9b']['files']}
    ko = {f['kind']: os.path.basename(f['path']) for f in lock()['paddleocr-vl-1.6']['files']}
    ok(rc == 0 and k9 == {'model': 'Qwen3.5-9B-Q4_K_M.gguf', 'mmproj': 'mmproj-F16.gguf'} and ko == {'model': 'PaddleOCR-VL-1.6.gguf', 'mmproj': 'PaddleOCR-VL-1.6-mmproj.gguf'},
       'the right file of several: Q4_K_M over Q8_0, the F16 vision file, the OCR model apart from its vision file')
    rc, out = lp('fetch', 'whisper-large-v3-turbo')
    w = lock().get('whisper-large-v3-turbo', {})
    ok(rc == 0 and os.path.basename(w['files'][0]['path']) == 'ggml-large-v3-turbo-q8_0.bin' and w['program']['zip'] == 'whisper-cublas-12.4.0-bin-x64.zip'
       and w['program']['tag'] == 'v9.9.9' and os.path.exists(w['program']['path']), 'whisper: the model file and the CUDA 12 build from the newest release that has one, checked against GitHub\'s digest')
    hist = [json.loads(l) for l in open(os.path.join(ROOT, 'models.lock.history.jsonl'))]
    ok(len(hist) >= 7 and {h['model'] for h in hist} == set(lock()), 'every fetch is also kept in a history file')
    SLIP[0] = True
    rc, out = lp('fetch', 'whisper-large-v3-turbo')
    ok(rc != 0 and 'outside its folder' in out and not os.path.exists(os.path.join(BIG, 'escaped.txt')) and lock()['whisper-large-v3-turbo']['program']['path'] == w['program']['path']
       and any('.old-' in f for f in os.listdir(BIG)), 'a zip with a path outside its folder is refused; the earlier one stays, the old zip is kept')
    SLIP[0] = False
    rc, out = lp('fetch', 'nope'); ok(rc != 0 and 'Unknown model' in out, 'an unknown name is refused')
    sys.path.insert(0, os.path.join(HERE, '..'))
    os.environ.update(LOCAL_MODEL_ROOT=ROOT, LOCAL_MODEL_LOG=LOG, LOCAL_MODEL_HF='https://evil.example', LOCAL_MODEL_GH='http://127.0.0.1:1/x')
    import local
    ok(local.HF == 'https://huggingface.co' and local.GH == 'https://api.github.com', 'downloads come only from Hugging Face and GitHub')
    rc, out = lp('models')
    ok(rc == 0 and out.count('SHA-256 checked') == 6 and 'Fetched in all' in out, 'models lists all six as fetched')
    # smoke tests on the stand-in server
    rc, out = lp('--model', 'qwen3-reranker-0.6b', 'smoke'); a = json.load(open(os.path.join(T, 'argv-8186.json')))
    ok(rc == 0 and 'PASS' in out and '--reranking' in a and a[a.index('-m') + 1] == rr and a[a.index('--host') + 1] == '127.0.0.1', 'smoke: the reranker puts the invoice first')
    rc, out = lp('--model', 'qwen3-embedding-0.6b', 'smoke'); a = json.load(open(os.path.join(T, 'argv-8185.json')))
    ok(rc == 0 and 'PASS' in out and '--embedding' in a and a[a.index('--pooling') + 1] == 'last', 'smoke: embeddings put the two invoice lines closest')
    rc, out = lp('--model', 'paddleocr-vl-1.6', 'smoke'); a = json.load(open(os.path.join(T, 'argv-8184.json')))
    ok(rc == 0 and 'PASS' in out and a[a.index('--mmproj') + 1].endswith('PaddleOCR-VL-1.6-mmproj.gguf'), 'smoke: OCR reads the sample invoice')
    os.chmod(w['program']['path'], 0o755)
    rc, out = lp('--model', 'whisper-large-v3-turbo', 'smoke'); ok(rc == 0 and 'whisper.cpp ran' in out, 'smoke: whisper.cpp runs')
    rc, out = lp('--model', 'whisper-large-v3-turbo', 'start'); ok(rc != 0 and 'no server' in out, 'whisper has no server to start')
    st = lambda n: json.load(open(os.path.join(ROOT, f'state-{n}.json'))) if n else json.load(open(os.path.join(ROOT, 'state.json')))
    ok(not st('qwen3-reranker-0.6b').get('pid'), 'smoke unloads the model afterwards')
    # the main model runs alone: loading it stops idle small ones, and loading a small one stops an idle main model
    lp('--model', 'qwen3-embedding-0.6b', 'start'); lp('--model', 'qwen3-reranker-0.6b', 'start')
    ok(st('qwen3-embedding-0.6b').get('pid') and st('qwen3-reranker-0.6b').get('pid'), 'small models share the GPU')
    rc, out = lp('start')
    ok(rc == 0 and not st('qwen3-embedding-0.6b').get('pid') and not st('qwen3-reranker-0.6b').get('pid') and st(None).get('pid'), 'the main model loads alone: idle small ones unload first')
    s = st(None); s['busy'] = {'999999': __import__('time').time()}; json.dump(s, open(os.path.join(ROOT, 'state.json'), 'w'))
    rc, out = lp('--model', 'qwen3-embedding-0.6b', 'start')
    ok(rc != 0 and 'running a job' in out and st(None).get('pid'), 'a model in use is never stopped to make room')
    s['busy'] = {}; json.dump(s, open(os.path.join(ROOT, 'state.json'), 'w'))
    rc, out = lp('--model', 'qwen3-embedding-0.6b', 'start')
    ok(rc == 0 and not st(None).get('pid') and st('qwen3-embedding-0.6b').get('pid'), 'an idle main model unloads before a small one loads')
    rc, out = lp('--model', 'qwen3-embedding-0.6b', 'doctor', '--deep'); ok(rc == 0 and 'matches' in out, 'doctor --model checks that model\'s fingerprint')
finally:
    for n in ('qwen3-embedding-0.6b', 'qwen3-reranker-0.6b', 'paddleocr-vl-1.6'): lp('--model', n, 'stop')
    lp('stop'); srv.shutdown()
    shutil.rmtree(T, ignore_errors=True)
print(f'\n{"all passed" if not fails else f"{fails} failed"}')
sys.exit(1 if fails else 0)
