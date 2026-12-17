"""Tests for local.py with a stand-in llama-server and a stand-in nvidia-smi (no GPU or model needed).
usage: python tests/test_local.py"""
import json, os, shutil, subprocess, sys, tempfile, textwrap
HERE = os.path.dirname(os.path.abspath(__file__)); LOCAL = os.path.join(HERE, '..', 'local.py')
EVAL = None   # set below: a small test-case folder in place of the shipped one
T = tempfile.mkdtemp(prefix='localpy-'); ROOT = os.path.join(T, 'Local model'); LOG = os.path.join(T, 'Local model log'); BIN = os.path.join(T, 'bin')
os.makedirs(os.path.join(ROOT, 'llama.cpp')); os.makedirs(BIN)
mdir = os.path.join(ROOT, 'models', 'Qwen4-35B-A3B', 'UD-IQ4_XS'); os.makedirs(mdir)
import hashlib
hashes = {}
for i in (1, 2):
    n = f'Qwen4-35B-A3B-UD-IQ4_XS-0000{i}-of-00002.gguf'; p = os.path.join(mdir, n); open(p, 'wb').write(b'fake model part %d' % i)
    hashes[n] = hashlib.sha256(open(p, 'rb').read()).hexdigest()
# stand-in llama-server: answers /health and /v1/chat/completions, and records the request it got
srv = os.path.join(ROOT, 'llama.cpp', 'llama-server')
open(srv, 'w').write(textwrap.dedent(f'''\
    #!{sys.executable}
    import json, sys
    from http.server import BaseHTTPRequestHandler, HTTPServer
    if '--help' in sys.argv: print('--load-mode --lazy-mode -ot --flash-attn --no-webui'); sys.exit(0)
    if '--version' in sys.argv: print('version: 13369 (stand-in)'); sys.exit(0)
    a = sys.argv; host = a[a.index('--host') + 1]; port = int(a[a.index('--port') + 1])
    open({json.dumps(os.path.join(T, 'argv.json'))}, 'w').write(json.dumps(a))
    import os; open({json.dumps(os.path.join(T, 'env.json'))}, 'w').write(json.dumps({{'CUDA_CACHE_MAXSIZE': os.environ.get('CUDA_CACHE_MAXSIZE')}}))
    class H(BaseHTTPRequestHandler):
        def log_message(self, *x): pass
        def do_GET(self):
            self.send_response(200 if self.path == '/health' else 404); self.end_headers(); self.wfile.write(b'{{"status":"ok"}}')
        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            open({json.dumps(os.path.join(T, 'req.json'))}, 'w').write(json.dumps(req))
            with open({json.dumps(os.path.join(T, 'reqs.jsonl'))}, 'a') as fh: fh.write(json.dumps(req) + '\\n')
            # scripted answers: the first "when" rule whose text is in the request, else the next queued answer, else the default
            try: sc = json.load(open({json.dumps(os.path.join(T, 'script.json'))}))
            except (OSError, ValueError): sc = {{}}
            blob = json.dumps(req, ensure_ascii=False); content = None
            for needle, ans in sc.get('when', []):
                if needle in blob: content = ans; break
            if content is None and sc.get('queue'):
                content = sc['queue'].pop(0); json.dump(sc, open({json.dumps(os.path.join(T, 'script.json'))}, 'w'))
            if content is None: content = sc.get('default', '- Decision: ship Friday\\n- Unsure: the venue\\n- notes.md \u2192 call notes.md')
            out = {{'choices': [{{'message': {{'content': content}}, 'finish_reason': 'stop'}}], 'usage': {{'prompt_tokens': 120, 'completion_tokens': 14}}}}
            b = json.dumps(out).encode(); self.send_response(200); self.send_header('Content-Type', 'application/json'); self.end_headers(); self.wfile.write(b)
    HTTPServer((host, port), H).serve_forever()
    '''))
os.chmod(srv, 0o755)
def fake_smi(used, temp):
    p = os.path.join(BIN, 'nvidia-smi'); open(p, 'w').write(f'#!/bin/sh\necho "{used}, 24564, {temp}, 35.2"\n'); os.chmod(p, 0o755)
# written with a byte-order mark, the way Windows PowerShell 5.1 writes UTF-8
open(os.path.join(ROOT, 'config.json'), 'w', encoding='utf-8-sig').write(json.dumps({'model_sha256': hashes, 'port': 18181, 'load_timeout_s': 20}))
EVAL = os.path.join(T, 'evalset'); os.makedirs(os.path.join(EVAL, 'summarize'))
env = dict(os.environ, LOCAL_MODEL_NO_WATCHER='1', LOCAL_MODEL_ROOT=ROOT, LOCAL_MODEL_LOG=LOG, LOCAL_MODEL_EVALSET=EVAL, PATH=BIN + os.pathsep + os.environ['PATH'])
SCRIPT = os.path.join(T, 'script.json')
def script(**kw):
    json.dump(kw, open(SCRIPT, 'w'))
def requests():
    p = os.path.join(T, 'reqs.jsonl')
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []
def jobs_in_log():
    return [json.loads(l) for f in sorted(os.listdir(LOG)) if f.startswith('jobs-') for l in open(os.path.join(LOG, f)) if l.strip()]
def lp(*a, extra_env=None):
    r = subprocess.run([sys.executable, LOCAL, *a], capture_output=True, text=True, env=dict(env, **(extra_env or {})), timeout=60, encoding='utf-8', errors='replace')
    return r.returncode, r.stdout + r.stderr
fails = 0
def ok(cond, what):
    global fails
    print(('PASS ' if cond else 'FAIL ') + what); fails += 0 if cond else 1
notes = os.path.join(T, 'meeting notes.md'); open(notes, 'w').write('# Call\nWe ship Friday. Venue TBD.\n')
# ---- harness pieces on their own
sys.path.insert(0, os.path.join(HERE, '..')); import harness  # noqa: E402
pa = harness.parse_amount
ok([pa(x)[0] for x in ('-150', '(75)', '$1,200.50', '1.200,50', '1,234,567', '1.234.567', '12,5', '\u221240')] ==
   [-150, -75, 1200.5, 1200.5, 1234567, 1234567, 12.5, -40], 'amounts: signs, brackets, US and European separators')
ok(pa('1.200')[0] is None and 'two ways' in pa('1.200')[1], 'an amount that could be read two ways is not guessed')
o = {'fields': 'item,amount', 'sum': 'amount'}
src = 'item,amount\nrefund,-150\nfee,"1.200,50"\nhold,(75)\n'
rows = [{'item': 'refund', 'amount': '-150'}, {'item': 'fee', 'amount': '1.200,50'}, {'item': 'hold', 'amount': '(75)'}]
ok('Total amount: 975.5' in harness.ex_render({'rows': rows, 'unsure': []}, o), 'the total counts a minus, brackets and a European decimal comma')
e, _ = harness.ex_check({'rows': [dict(rows[0], amount='150')] + rows[1:], 'unsure': []}, src, o, {})
ok(any('sign included' in x for x in e), 'a dropped minus sign is sent back')
r2 = harness.ex_render({'rows': [{'item': 'x', 'amount': '1.200'}], 'unsure': []}, o)
ok('No total' in r2 and 'Claude adds it up' in r2, 'with an amount that could be read two ways there is no total, and no crash')
libd = os.path.join(T, 'libtest'); os.makedirs(os.path.join(libd, 'library'))
with open(os.path.join(libd, 'library', 'pairs.jsonl'), 'w') as fh:
    fh.write(json.dumps({'id': 'j1', 'job_type': 'extract', 'task': 't', 'input': 'date,total\n2026-11-03,600\n', 'gold': {'rows': []}, 'result': 'passed'}) + '\n')
    fh.write(json.dumps({'id': 'j2', 'job_type': 'extract', 'task': 't', 'input': 'other text entirely', 'gold': {'rows': []}, 'result': 'passed'}) + '\n')
ok([p['id'] for p in harness.Library(libd, skip_input='date,total\n2026-11-03,600\n').all()] == ['j2'],
   'a test case never gets an answer to its own input as a worked example, whatever job wrote it')
calls = []
def ask_bad_then_fail(msgs, schema, mt, attempt):
    calls.append(len(msgs))
    if attempt == 0: return 'not json', 'stop', {}
    raise RuntimeError('context is full')
rec = harness.run_job('extract', 't', src, o, '## Instructions\nCopy.', None, ask_bad_then_fail, 500)
ok(rec['escalated'] and len(rec['tries']) == 2 and 'could not answer the retry' in rec['tries'][1]['errors'][0], 'a retry the model cannot answer goes to Claude, not lost')
def ask_down(msgs, schema, mt, attempt): raise RuntimeError('down')
try:
    harness.run_job('extract', 't', src, o, '## Instructions\nCopy.', None, ask_down, 500); ok(False, 'a model that is down on the first call is reported')
except RuntimeError:
    ok(True, 'a model that is down on the first call is reported')
try:
    fake_smi(300, 45)
    rc, out = lp('doctor', '--deep'); ok(rc == 0 and 'All good' in out, 'doctor: install looks right, fingerprints match')
    fake_smi(3100, 45)
    rc, out = lp('start'); ok(rc != 0 and 'Another app' in out, 'start refuses when another app uses 3.1 GB of GPU memory')
    fake_smi(300, 86)
    rc, out = lp('start'); ok(rc != 0 and '86 C' in out, 'start refuses when the GPU is at 86 C')
    fake_smi(300, 45)
    rc, out = lp('run', '--job', 'text', '--task', 'List the decisions', '--in', notes)
    ok(rc == 0 and 'Decision: ship Friday' in out, 'run: the answer comes back')
    argv = json.load(open(os.path.join(T, 'argv.json')))
    ok(argv[argv.index('--host') + 1] == '127.0.0.1' and '-c' in argv and argv[argv.index('-c') + 1] == '32768', 'server bound to 127.0.0.1 with a 32K context')
    ok(json.load(open(os.path.join(T, 'env.json')))['CUDA_CACHE_MAXSIZE'] == str(4 << 30), 'the server keeps its compiled GPU code (4 GB cache) for quick later starts')
    ok('--parallel' in argv and argv[argv.index('--parallel') + 1] == '1' and 'per_layer_token_embd=CPU' in argv, 'one job at a time, engram table kept off the GPU')
    req = json.load(open(os.path.join(T, 'req.json')))
    ok('tools' not in req and req['chat_template_kwargs']['enable_thinking'] is False and req['temperature'] == 0.7 and req['presence_penalty'] == 1.5, 'no tools, non-thinking sampling as Qwen recommends')
    ok('We ship Friday' in req['messages'][-1]['content'], 'the file text reaches the model')
    ok(req['messages'][0]['role'] == 'system' and 'Claude checks every answer' in req['messages'][0]['content'], 'the job runs under its rules')
    logs = [os.path.join(LOG, f) for f in os.listdir(LOG) if f.startswith('jobs-')]
    lines = [json.loads(l) for l in open(logs[0])]
    j = lines[-1]
    ok(j['type'] == 'job' and j['v'] == 1 and j['inputs'][0]['sha256'] == hashlib.sha256(open(notes, 'rb').read()).hexdigest(), 'log line: job with input fingerprint')
    ok(os.path.exists(j['answer']) and hashlib.sha256(open(j['answer'], 'rb').read()).hexdigest() == j['answer_sha256'], 'answer saved beside the log with its fingerprint')
    rc, out = lp('check', j['id'], 'passed', '--note', 'Matches the notes', '--session', 'sess-1')
    ok(rc == 0, 'check recorded')
    c = [json.loads(l) for l in open(logs[0])][-1]
    ok(c['type'] == 'check' and c['job'] == j['id'] and c['result'] == 'passed' and c['session'] == 'sess-1', 'check line links to the job and the Claude session')
    rc, out = lp('check', 'nope', 'passed'); ok(rc != 0, 'check refuses an unknown job')
    rc, out = lp('stats'); ok('text: full checks' in out, 'trust ladder starts at full checks')
    for i in range(20):
        lp('run', '--job', 'text', '--task', 't', '--text', 'x')
    jobs = [json.loads(l) for l in open(logs[0]) if '"type": "job"' in l]
    for jj in jobs[1:]:
        lp('check', jj['id'], 'passed')
    rc, out = lp('stats'); ok('text: full checks (no automatic checks' in out, 'a job type with no automatic checks never earns spot checks, even after 20 passes')
    lp('run', '--job', 'text', '--task', 't', '--text', 'x'); last = [json.loads(l) for l in open(logs[0]) if '"type": "job"' in l][-1]
    rc, out = lp('check', last['id'], 'rejected'); ok(rc != 0 and '--note' in out, 'a rejection must say what was wrong (the lesson)')
    lp('check', last['id'], 'rejected', '--note', 'Answered a different question', '--corrected', notes)
    rc, out = lp('stats'); ok('text: Claude does it' not in out and 'text: full checks' in out, 'one rejection: back to full checks')
    rc, out = lp('run', '--job', 'text', '--task', 't', '--text', 'x'); ok(rc != 0 and 'lesson' in out and 'rules text' in out, 'no job of that type runs while its lesson is owed')
    rc, out = lp('rules', 'text', '--no-change', '--from', last['id'], '--reason', 'A one-off: the task was unclear')
    rc, out = lp('run', '--job', 'text', '--task', 't', '--text', 'x'); ok(rc == 0, 'once the lesson is recorded, jobs run again')
    last = [json.loads(l) for l in open(logs[0]) if '"type": "job"' in l][-1]
    lp('check', last['id'], 'rejected', '--note', 'Wrong again, it ignored the file', '--corrected', notes)
    rc, out = lp('stats'); ok('text: Claude does it' in out, 'two rejections in a row: Claude does it')
    lp('rules', 'text', '--no-change', '--from', last['id'], '--reason', 'Covered by the ladder: Claude does these now')
    big = os.path.join(T, 'big.txt'); open(big, 'w').write('x' * 200000)
    rc, out = lp('run', '--job', 'text', '--task', 't', '--in', big); ok(rc != 0 and 'Split the job' in out, 'too much text is refused, not cut off silently')
    rc, out = lp('run', '--job', 'text', '--task', 't', '--text', 'x' * 120000); ok(rc != 0 and 'Split the job' in out, 'too much inline text is refused too')
    rc, out = lp('run', '--job', 'text', '--task', 't', '--in', notes, '--max-tokens', '40000'); ok(rc != 0 and 'Split the job' in out, 'an answer size past the context is refused')
    rc, out = lp('run', '--job', 'text', '--task', 't', '--text', 'x', extra_env={'PYTHONIOENCODING': 'cp1252'})
    ok(rc == 0 and '\u2192' in out and 'Traceback' not in out, 'an answer with an arrow prints on a Windows-style pipe')
    st = json.load(open(os.path.join(ROOT, 'state.json'))); st['last_used'] -= 3600; json.dump(st, open(os.path.join(ROOT, 'state.json'), 'w'))
    st = json.load(open(os.path.join(ROOT, 'state.json'))); st['busy_since'] = __import__('time').time(); json.dump(st, open(os.path.join(ROOT, 'state.json'), 'w'))
    rc, out = lp('idle'); ok('stopped' not in out, 'idle leaves the model alone while a job is running')
    st['busy_since'] = 0; json.dump(st, open(os.path.join(ROOT, 'state.json'), 'w'))
    rc, out = lp('idle'); ok('nothing ran for' in out, 'idle: unloads after the hold time')
    rc, out = lp('run', '--job', 'text', '--task', 't', '--text', 'x', '--last'); ok('batch finished' in out, '--last unloads at the end of a batch')
    json.dump({'model_sha256': hashes, 'host': '0.0.0.0'}, open(os.path.join(ROOT, 'config.json'), 'w'))
    rc, out = lp('start'); ok(rc != 0 and '127.0.0.1 only' in out, 'refuses any address but 127.0.0.1')
    json.dump({'model_sha256': hashes, 'port': 18181, 'extra_args': ['--host', '0.0.0.0']}, open(os.path.join(ROOT, 'config.json'), 'w'))
    rc, out = lp('start'); ok(rc != 0 and '127.0.0.1 only' in out, 'extra_args can\'t reopen the server to the network')
    json.dump({'model_sha256': hashes, 'port': 18181, 'load_timeout_s': 20}, open(os.path.join(ROOT, 'config.json'), 'w'))
    rc, out = lp('run', '--job', '../../evil', '--task', 't', '--text', 'x'); ok(rc != 0 and 'Unknown job type' in out, 'only known job types run, so a job name can\'t steer where the answer file goes')
    rc, out = lp('run', '--job', 'text', '--task', 't', '--in', os.path.join(T, 'no such file.md')); ok(rc != 0 and 'Could not read' in out and 'Traceback' not in out, 'a missing input file gets a plain message')
    # a PID left in the state file that now belongs to another program is never stopped
    other = subprocess.Popen(['sleep', '120']); st = json.load(open(os.path.join(ROOT, 'state.json')))
    st.update(pid=other.pid, last_used=0); json.dump(st, open(os.path.join(ROOT, 'state.json'), 'w'))
    lp('idle'); lp('stop'); ok(other.poll() is None, 'stop and idle never close another program that reused the old PID')
    other.kill(); st.pop('pid'); json.dump(st, open(os.path.join(ROOT, 'state.json'), 'w'))
    # ---------------------------------------------------------------- the harness and the learning loop
    def item(kind, quote, text=None): return {'kind': kind, 'text': text or quote, 'quote': quote}
    call = open(os.path.join(HERE, '..', 'trial', 'call notes.md'), encoding='utf-8').read()
    call_md = os.path.join(T, 'call notes.md'); open(call_md, 'w', encoding='utf-8').write(call)
    B_good = {'items': [item('decision', 'We agreed the LED wall goes stage left, not center.'),
                        item('decision', 'Load-in moves from 7 AM to 9 AM because the dock is booked.'),
                        item('open_question', 'Still open: does the client want a confidence monitor for the speaker?'),
                        item('decision', 'We agreed two A2s instead of one.'),
                        item('open_question', 'Still open: who provides the playback laptop, us or the client?'),
                        item('info', 'Parking for crew is in Lot C, validated.')], 'unsure': []}
    B_wrong = json.loads(json.dumps(B_good)); B_wrong['items'][5]['kind'] = 'decision'      # the parking miss from the laptop trial
    bad_quote = json.loads(json.dumps(B_good)); bad_quote['items'][0]['quote'] = 'We agreed the LED wall goes center stage.'
    A_src = 'Advance notes\n- Crew call is 7 AM.\n- Parking is in Lot C.'
    A_good = {'items': [item('info', 'Crew call is 7 AM.'), item('info', 'Parking is in Lot C.')], 'unsure': []}
    A_wrong = {'items': [item('info', 'Crew call is 7 AM.'), item('decision', 'Parking is in Lot C.')], 'unsure': []}
    C_src = 'Quick call\nWe agreed on Hall B for the party.'
    C_good = {'items': [item('decision', 'We agreed on Hall B for the party.')], 'unsure': []}
    for cid, src, gold in (('case-a', A_src, A_good), ('case-c', C_src, C_good)):
        json.dump({'id': cid, 'job_type': 'summarize', 'task': 'List every decision and every open question.', 'input': src, 'gold': gold},
                  open(os.path.join(EVAL, 'summarize', cid + '.json'), 'w'))
    VERIFY = [['"content": "Parking', json.dumps({'kind': 'info', 'why': 'a fact nobody chose'})],
              ['"content": "We agreed', json.dumps({'kind': 'decision', 'why': 'agreed in the meeting'})],
              ['"content": "Load-in', json.dumps({'kind': 'decision', 'why': 'the time was changed'})]]
    J = json.dumps
    BASE_WHEN = [['BREAK-MARKER', J(A_wrong)]] + VERIFY + [['Advance notes', J(A_good)], ['Quick call', J(C_good)],
                 ['GOOD-MARKER', J(B_good)], ['Still open: does the client', J(B_wrong)]]
    open(os.path.join(T, 'reqs.jsonl'), 'w').close()
    script(when=VERIFY, queue=[J(bad_quote), J(B_wrong)])
    rc, out = lp('run', '--job', 'summarize', '--task', 'List every decision and every open question.', '--in', call_md)
    rq = requests(); main = [r for r in rq if 'response_format' in r and r['response_format']['json_schema']['schema']['required'] == ['items', 'unsure']]
    ok(rc == 0 and '2 tries' in out, 'a quote that is not in the source is sent back, and the second try is checked again')
    ok(main and main[0]['temperature'] == 0.3 and 'presence_penalty' not in main[0] and main[0]['chat_template_kwargs']['enable_thinking'] is False,
       'structured jobs: JSON shape enforced by the server, low temperature, no presence penalty, no thinking')
    ok(len(main) == 2 and 'Your answer broke these rules' in main[1]['messages'][-1]['content'] and 'is not in the source word for word' in main[1]['messages'][-1]['content'],
       'the retry tells the model exactly what broke')
    ok('Parking is in Lot C' not in main[0]['messages'][0]['content'] and 'Parking for crew is in Lot C' in main[0]['messages'][0]['content'],
       'the summarize rules carry the parking lesson from the laptop trial')
    ok('REVIEW GATE' in out and 'Parking for crew' in out and 'second look calls it info' in out and 'show no choice being made' in out,
       'the parking line is flagged twice for Claude: no decision wording, and a second look calls it information')
    j = [r for r in jobs_in_log() if r.get('type') == 'job'][-1]
    recd = json.load(open(j['record'], encoding='utf-8'))
    ok(j['harness']['tries'] == 2 and j['harness']['flags'] >= 2 and j['harness']['rules_version'] == 1 and recd['input'].startswith('# Call'),
       'the log line and the job record keep the tries, flags, rules version and the source')
    ok(open(j['answer'], encoding='utf-8').read().startswith('<!-- local model answer') and '## Decisions' in open(j['answer'], encoding='utf-8').read(),
       'the saved answer reads as Markdown and is marked as not checked yet')
    jid = j['id']
    wrong_fix = os.path.join(T, 'wrong fix.json'); json.dump(bad_quote, open(wrong_fix, 'w'))
    rc, out = lp('check', jid, 'fixed', '--note', 'Parking is information, not a decision', '--corrected', wrong_fix)
    ok(rc != 0 and 'breaks the checks' in out, 'a corrected answer that breaks the checks is refused (it would teach the mistake)')
    fix = os.path.join(T, 'fixed.json'); json.dump(B_good, open(fix, 'w'))
    rc, out = lp('check', jid, 'fixed', '--note', 'Parking is information, not a decision', '--corrected', fix, '--tag', 'decision-vs-info')
    pairs = [json.loads(l) for l in open(os.path.join(LOG, 'library', 'pairs.jsonl'), encoding='utf-8')]
    ok(rc == 0 and pairs[-1]['id'] == jid and pairs[-1]['gold'] == B_good and pairs[-1]['model_answer'] == B_wrong and pairs[-1]['tags'] == ['decision-vs-info'],
       'the fix is saved as a training pair: source, model answer, Claude\'s answer, note')
    ok(os.path.exists(os.path.join(LOG, 'evalset', 'summarize', jid + '.json')), 'the corrected job becomes a permanent test case')
    rc, out = lp('run', '--job', 'summarize', '--task', 't', '--in', call_md)
    ok(rc != 0 and 'not in its rules yet' in out, 'no summarize job runs until the lesson is in the rules')
    rc, out = lp('rules', 'summarize')
    ok('1 lesson(s) owed' in out and 'Parking is information' in out and 'model had:' in out and '"kind": "decision", "quote": "Parking for crew' in out,
       'rules shows the lesson owed with what the model did and what Claude made of it')
    rules_md = open(os.path.join(LOG, 'rules', 'summarize', 'rules.md'), encoding='utf-8').read()
    broken = os.path.join(T, 'rules broken.md'); open(broken, 'w', encoding='utf-8').write(rules_md.replace('## Lessons\n', '## Lessons\n- BREAK-MARKER\n'))
    script(when=BASE_WHEN)
    rc, out = lp('rules', 'summarize', '--set', broken, '--from', jid, '--reason', 'Try a lesson that breaks other cases')
    refused = os.listdir(os.path.join(LOG, 'rules', 'summarize', 'refused'))
    ok(rc != 0 and 'Not adopted' in out and 'case-a' in out and len(refused) == 1, 'a rules change that makes a passing case fail is refused, and kept')
    ok('<!-- version 1 -->' in open(os.path.join(LOG, 'rules', 'summarize', 'rules.md'), encoding='utf-8').read(), 'the rules in force stay as they were')
    good = os.path.join(T, 'rules good.md')
    open(good, 'w', encoding='utf-8').write(rules_md.replace('## Lessons\n', '## Lessons\n- (GOOD-MARKER) A fact stated firmly is still information.\n'))
    n_reqs = len(requests())
    rc, out = lp('rules', 'summarize', '--set', good, '--from', jid, '--reason', 'Parking and other stated facts are information')
    ok(rc == 0 and 'Adopted' in out and 'v2' in out, 'a rules change that passes every case adopts as v2')
    ok(not any('BREAK' in json.dumps(r) for r in requests()[n_reqs:]) and len(os.listdir(os.path.join(LOG, 'rules', 'summarize', 'versions'))) == 2,
       'every version is kept, the old results are reused, not rerun')
    lines = jobs_in_log()
    rl = [r for r in lines if r.get('type') == 'rules' and r['job_type'] == 'summarize']
    ok([(r['status'], r.get('rules_version')) for r in rl] == [('adopted', 1), ('refused', None), ('adopted', 2)] and rl[0]['reason'].startswith('Starting rules') and rl[-1]['from_jobs'] == [jid] and rl[-1]['eval']['passed'] == 3 and rl[-1]['eval']['before'] == 2
       and rl[-1]['eval']['now_passing_from_lessons'] == [jid], 'both rules changes are logged with their test results')
    rc, out = lp('run', '--job', 'summarize', '--task', 'List every decision and every open question.', '--in', call_md)
    last = requests()[-1] if 'response_format' not in requests()[-1] else requests()[-1]
    mains = [r for r in requests() if r.get('response_format', {}).get('json_schema', {}).get('schema', {}).get('required') == ['items', 'unsure']]
    m = mains[-1]['messages']
    ok(rc == 0 and 'GOOD-MARKER' in m[0]['content'] and any(x['role'] == 'assistant' and json.loads(x['content']) == B_good for x in m[1:-1]),
       'the next job starts from the new rules, with Claude\'s corrected answer as a worked example')
    ok('second look' not in out, 'with the lesson learned, the parking line is no longer flagged')
    script(when=VERIFY, queue=[J(bad_quote)] * 3)
    rc, out = lp('run', '--job', 'summarize', '--task', 't', '--in', call_md)
    j = [r for r in jobs_in_log() if r.get('type') == 'job'][-1]
    ok(rc == 3 and 'Claude does this one' in out and j['harness']['escalated'] is True, 'three broken answers: the job goes to Claude, and the log says so')
    lp('check', j['id'], 'rejected', '--note', 'The model kept misquoting the notes', '--corrected', fix)
    tries3 = [r for r in requests() if r.get('response_format', {}).get('json_schema', {}).get('schema', {}).get('required') == ['items', 'unsure']][-3:]
    ok(len(tries3[1]['messages']) == len(tries3[2]['messages']) == len(tries3[0]['messages']) + 2,
       'a retry sends the job plus only the latest failed try, so the prompt never grows past one retry')
    rc, out = lp('run', '--job', 'summarize', '--task', 't', '--in', call_md, '--rules-pending')
    jp = [r for r in jobs_in_log() if r.get('type') == 'job'][-1]
    ok(jp['harness'].get('rules_pending') == [j['id']], 'a job run with --rules-pending says in the log which lesson it did not have yet')
    rc, out = lp('rules', 'summarize', '--no-change', '--from', j['id'], '--reason', 'Misquotes are already caught by the checks')
    ok(rc == 0 and lp('run', '--job', 'summarize', '--task', 't', '--in', call_md, '--rules-pending')[0] in (0, 3), 'a lesson can be closed as needing no change')
    # extract: values copied, never computed; the total is added up by local.py
    jobs_csv = os.path.join(HERE, '..', 'trial', 'jobs.csv')
    rows = [{'date': '2026-11-03', 'client': 'Northlight', 'total': '600'}, {'date': '2026-11-09', 'client': 'Northlight', 'total': '780'},
            {'date': '2026-11-17', 'client': 'Brightway', 'total': '600'}, {'date': '2026-11-24', 'client': 'Brightway', 'total': '500'}]
    computed = json.loads(json.dumps(rows)); computed[1]['total'] = '720'      # 12 h x 60, missing the overtime
    script(queue=[J({'rows': computed, 'unsure': []}), J({'rows': rows, 'unsure': []})])
    rc, out = lp('run', '--job', 'extract', '--task', 'List each job with its date, client and total.', '--in', jobs_csv, '--fields', 'date,client,total', '--sum', 'total')
    ok(rc == 0 and '720 is not a number in the source' not in out and '2 tries' in out and 'Total total: 2480' in out and 'not by the model' in out,
       'extract: a computed value is sent back; the grand total comes from local.py')
    # rename-list: every file once, extension kept, no two files with one name
    names = os.path.join(HERE, '..', 'trial', 'file names.txt')
    dup = {'renames': [{'old': 'IMG_4412.jpg', 'new': 'LED wall.jpg', 'why': ''}, {'old': 'final_FINAL_v3 (2).pdf', 'new': 'Contract.docx', 'why': ''},
                       {'old': 'untitled.wav', 'new': 'LED wall.jpg', 'why': ''}], 'unsure': []}
    good_rn = {'renames': [{'old': 'IMG_4412.jpg', 'new': 'Stage left LED wall at load-in.jpg', 'why': ''},
                           {'old': 'final_FINAL_v3 (2).pdf', 'new': 'Pier 9 signed crew contract.pdf', 'why': ''},
                           {'old': 'untitled.wav', 'new': 'Hall B room tone.wav', 'why': ''}], 'unsure': []}
    open(os.path.join(T, 'reqs.jsonl'), 'w').close()
    script(queue=[J(dup), J(good_rn)])
    rc, out = lp('run', '--job', 'rename-list', '--task', 'Name each file.', '--in', names)
    retry = requests()[-1]['messages'][-1]['content']
    ok(rc == 0 and 'must keep the extension ".pdf"' in retry and 'would both be called' in retry and 'Pier 9 signed crew contract.pdf' in out,
       'rename-list: a changed extension and two files with one name are sent back')
    rc, out = lp('run', '--job', 'classify', '--task', 'Label these.', '--text', 'a b c')
    ok(rc == 3 or 'needs --labels' in out, 'classify without labels can\'t pass its checks')
    # the eval command, the scoreboard, and the training export
    script(when=BASE_WHEN)
    rc, out = lp('eval', '--job', 'summarize')
    ev = [r for r in jobs_in_log() if r.get('type') == 'eval'][-1]
    ok(rc == 0 and 'summarize v2: 4 of 4 test cases passed' in out and ev['rules_version'] == 2 and ev['total'] == 4 and ev['passed'] == 4,
       'eval runs every case (2 written by hand, 2 grown from Claude\'s corrections) and logs the result')
    # the same test cases on one of the other models: logged under its name, so the main model's record is not mixed in
    gg = os.path.join(T, 'big', 'models', 'qwen3.5-9b', 'Qwen3.5-9B-Q4_K_M.gguf'); os.makedirs(os.path.dirname(gg), exist_ok=True); open(gg, 'wb').write(b'nine')
    json.dump({'qwen3.5-9b': {'fetched': '2026-12-17T07:00:00Z', 'files': [{'kind': 'model', 'path': gg, 'size': 4,
               'sha256': hashlib.sha256(b'nine').hexdigest()}]}}, open(os.path.join(ROOT, 'models.lock.json'), 'w'))
    rc, out = lp('--model', 'qwen3.5-9b', 'eval', '--job', 'summarize', '--repeat', '2', '--last')
    ev9 = [r for r in jobs_in_log() if r.get('type') == 'eval'][-1]
    a9 = json.load(open(os.path.join(T, 'argv.json')))
    ok(rc == 0 and ev9['model'] == 'qwen3.5-9b' and ev9['repeat'] == 2 and ev9['passed'] == 4 and '(2 of 2 runs)' in out
       and 'output tokens per second' in out and a9[a9.index('-m') + 1] == gg and a9[a9.index('--port') + 1] == '8182',
       'eval --model runs the cases on that model, twice each, logged under its name with its speed')
    ok(os.path.exists(os.path.join(ROOT, 'state-qwen3.5-9b.json')) and not (json.load(open(os.path.join(ROOT, 'state.json'))) if os.path.exists(os.path.join(ROOT, 'state.json')) else {}).get('pid'), 'the other model keeps its own state; the main one is untouched')
    rc, out = lp('--model', 'paddleocr-vl-1.6', 'run', '--job', 'text', '--task', 'x', '--text', 'y')
    ok(rc != 0 and 'does not do text jobs' in out, 'run starts only on a model that does text jobs')
    rc, out = lp('--model', 'qwen3.5-9b', 'check', 'x', 'passed'); ok(rc != 0 and 'shared by every model' in out, 'checks and rules take no --model')
    rc, out = lp('board')
    sb = json.load(open(os.path.join(LOG, 'scoreboard.json'), encoding='utf-8'))['job_types']
    ok(rc == 0 and sb['summarize']['rules_version'] == 2 and len(sb['summarize']['rule_changes']) == 3 and sb['summarize']['test_runs'][-2]['passed'] == 4 and sb['summarize']['test_runs'][-1]['model'] == 'qwen3.5-9b'
       and 'rules adopted' in out and 'passed as written' in out,
       'the scoreboard shows rules versions, changes and test runs per job type')
    exp = os.path.join(T, 'train.jsonl'); rc, out = lp('export-training', '--out', exp, '--job', 'summarize')
    ex = [json.loads(l) for l in open(exp, encoding='utf-8')]
    ok(rc == 0 and ex and ex[0]['messages'][2]['content'] == json.dumps(B_good, ensure_ascii=False) and ex[0]['messages'][0]['role'] == 'system',
       'export-training writes each checked answer as a chat example with Claude\'s version as the answer')
    # the router: each job type starts on the cheapest model that has earned it, and steps up when it fails its own checks
    def last_jobs(n): return [r for r in jobs_in_log() if r.get('type') == 'job'][-n:]
    def st9(): p = os.path.join(ROOT, 'state-qwen3.5-9b.json'); return json.load(open(p)) if os.path.exists(p) else {}
    rc, out = lp('route')
    ok(rc == 0 and 'summarize: starts on the main model (Qwen3.5-9B Q4_K_M: 8 of its last 8 runs passed)' in out,
       'route: 8 passing runs are not yet 9 of the last 10, so summarize starts on the main model')
    script(when=BASE_WHEN)
    rc, out = lp('run', '--job', 'summarize', '--task', 'List every decision and every open question.', '--in', call_md)
    ok(rc == 0 and last_jobs(1)[0]['tier'] == 'main', 'a job type the small model has not earned runs on the main model')
    lp('--model', 'qwen3.5-9b', 'eval', '--job', 'summarize', '--last')
    rc, out = lp('route'); ok('summarize: starts on Qwen3.5-9B Q4_K_M (Qwen3.5-9B Q4_K_M: 10 of its last 10 runs passed)' in out, 'route: 12 passing runs earn it')
    rc, out = lp('run', '--job', 'summarize', '--task', 'List every decision and every open question.', '--in', call_md)
    a9 = json.load(open(os.path.join(T, 'argv.json'))); j9 = last_jobs(1)[0]
    ok(rc == 0 and j9['tier'] == 'qwen3.5-9b' and a9[a9.index('--port') + 1] == '8182' and 'Qwen3.5-9B' in j9['model'],
       'once the small model passed 9 of its last 10 runs, the job starts on it')
    script(queue=['not json', 'not json', 'not json'], default=J(B_good))
    rc, out = lp('run', '--job', 'summarize', '--task', 'List every decision and every open question.', '--in', call_md)
    up, top = last_jobs(2)
    ok(rc == 0 and up['tier'] == 'qwen3.5-9b' and up['stepped_up_to'] == 'main' and top['tier'] == 'main' and top['stepped_up_from'] == 'qwen3.5-9b'
       and 'steps up to the main model' in out and not st9().get('pid'),
       'a job the small model fails steps up to the main model, and the idle small model unloads first')
    rc, out = lp('stats'); ok(up['id'] not in out, 'a job that stepped up is not waiting for a check')
    rc, out = lp('route'); ok('9 of its last 10 runs passed' in out, 'the failed try counts against the small model')
    fixed9 = os.path.join(T, 'fixed9.json'); open(fixed9, 'w', encoding='utf-8').write(J(B_good))
    lp('check', j9['id'], 'fixed', '--corrected', fixed9, '--note', 'the parking line is information, not a decision')
    rc, out = lp('route'); ok('summarize: starts on the main model (Qwen3.5-9B Q4_K_M: 8 of its last 10 runs passed)' in out,
                              'an answer Claude had to fix counts against the small model too, so it earns the job type again')
    lp('rules', 'summarize', '--no-change', '--from', j9['id'], '--reason', 'v2 already covers it')
    # spot checks need 20 passes AND a clean run of 3+ test cases of the rules in force
    script(when=BASE_WHEN)
    for i in range(20):
        lp('run', '--job', 'summarize', '--task', 'List every decision and every open question.', '--in', call_md)
        lp('check', [r for r in jobs_in_log() if r.get('type') == 'job'][-1]['id'], 'passed')
    rc, out = lp('stats'); ok('summarize: spot checks' in out, 'summarize earns spot checks: 20 passes and a clean test run of v2')
    open(good, 'a', encoding='utf-8').write('\n')
    rc, out = lp('rules', 'summarize', '--set', good, '--no-eval', 'whitespace only', '--reason', 'Tidy the file, nothing else')
    rc, out = lp('stats'); ok('summarize: full checks (needs a clean test run of rules v3)' in out, 'new rules lose spot checks until they are tested')
    # two jobs at once, or a long test run, never look idle to the watcher
    lp('run', '--job', 'text', '--task', 't', '--text', 'x')
    st = json.load(open(os.path.join(ROOT, 'state.json'))); st['last_used'] -= 3600; st['busy'] = {'424242': __import__('time').time()}
    json.dump(st, open(os.path.join(ROOT, 'state.json'), 'w'))
    rc, out = lp('idle'); ok('stopped' not in out and 'nothing ran' not in out, 'idle leaves the model alone while any process is using it')
    st['busy'] = {'424242': 0}; json.dump(st, open(os.path.join(ROOT, 'state.json'), 'w'))
    rc, out = lp('idle'); ok('nothing ran for' in out, 'a busy mark left by a crash runs out on its own')
    # ---------------------------------------------------------------- off when not used: the watcher unloads the model on its own
    import time as _t
    W = {'LOCAL_MODEL_NO_WATCHER': '0'}
    def state(): return json.load(open(os.path.join(ROOT, 'state.json')))
    def evs(): return [json.loads(l) for l in open(os.path.join(ROOT, 'server-events.jsonl'))] if os.path.exists(os.path.join(ROOT, 'server-events.jsonl')) else []
    def server_up(pid):   # running and not a zombie (a container's first process may not reap it)
        try: return open(f'/proc/{pid}/stat').read().rsplit(')', 1)[1].split()[0] != 'Z'
        except (OSError, IndexError): return False
    def wait_for(cond, secs):
        t0 = _t.time()
        while _t.time() - t0 < secs:
            if cond(): return True
            _t.sleep(0.25)
        return cond()
    lp('stop')
    rc, out = lp('status'); ok('Off: no local model is loaded' in out, 'status: off when nothing is loaded')
    json.dump({'model_sha256': hashes, 'port': 18181, 'load_timeout_s': 20, 'idle_unload_s': 5, 'watch_poll_s': 1}, open(os.path.join(ROOT, 'config.json'), 'w'))
    n_ev = len(evs())
    rc, out = lp('run', '--job', 'text', '--task', 't', '--text', 'x', extra_env=W); pid = state().get('pid')
    ok(rc == 0 and isinstance(pid, int) and server_up(pid), 'a job loads the model')
    ok(wait_for(lambda: (json.load(open(os.path.join(ROOT, 'watcher.json'))) if os.path.exists(os.path.join(ROOT, 'watcher.json')) else {}).get('pid'), 5),
       'the load starts a watcher beside the server')
    rc, out = lp('status'); ok('Loaded (pid' in out and 'unloads after 5 seconds' in out, 'status: loaded, with the idle time')
    ld = [e for e in evs()[n_ev:] if e.get('type') == 'load']
    ok(len(ld) == 1 and isinstance(ld[0].get('seconds'), (int, float)) and ld[0].get('vram_mb') is not None, 'the load is logged with its time and GPU memory')
    rc, out = lp('run', '--job', 'text', '--task', 't', '--text', 'x', extra_env=W)
    ok(rc == 0 and state().get('pid') == pid and len([e for e in evs()[n_ev:] if e.get('type') == 'load']) == 1, 'a job soon after reuses the loaded model')
    ok(wait_for(lambda: not server_up(pid) and 'pid' not in state(), 15), 'the watcher unloads the model once nothing used it for the idle time')
    un = [e for e in evs()[n_ev:] if e.get('type') == 'unload']
    ok(len(un) == 1 and un[0].get('reason') == 'nothing ran for 5 seconds' and un[0].get('gone') is True and 'vram_after_mb' in un[0], 'the unload is logged with its reason and the GPU memory after')
    ok(wait_for(lambda: not os.path.exists(os.path.join(ROOT, 'watcher.json')), 5), 'the watcher closes itself with the model')
    rc, out = lp('status'); ok('Off: no local model is loaded' in out and 'of them on their own' in out, 'status: off again, and counts the unload')
    rc, out = lp('stats'); ok('Local model:' in out and 'to load' in out, 'stats shows the load time and unloads')
    # a job in progress is never unloaded under it
    rc, out = lp('start', extra_env=W); pid = state().get('pid')
    st = state(); st['busy'] = {'424242': _t.time()}; json.dump(st, open(os.path.join(ROOT, 'state.json'), 'w'))
    _t.sleep(8); ok(server_up(pid) and state().get('pid') == pid, 'the watcher leaves the model loaded while a job is using it')
    st = state(); st['busy'] = {}; st['last_used'] = 0; json.dump(st, open(os.path.join(ROOT, 'state.json'), 'w'))
    ok(wait_for(lambda: not server_up(pid), 15), 'and unloads it once the job is done and the idle time has passed')
    # a stopped model takes its watcher with it
    rc, out = lp('start', extra_env=W); pid = state().get('pid'); wait_for(lambda: os.path.exists(os.path.join(ROOT, 'watcher.json')), 5)
    rc, out = lp('stop'); ok('stopped' in out and wait_for(lambda: not os.path.exists(os.path.join(ROOT, 'watcher.json')), 5), 'stop: the watcher closes too')
    # a config.json from before Dec 17 that still sets minutes is honoured
    json.dump({'model_sha256': hashes, 'port': 18181, 'load_timeout_s': 20, 'idle_unload_min': 1}, open(os.path.join(ROOT, 'config.json'), 'w'))
    lp('start'); st = state(); st['last_used'] -= 3600; json.dump(st, open(os.path.join(ROOT, 'state.json'), 'w'))
    rc, out = lp('idle'); ok('nothing ran for 60 seconds' in out, 'an old idle_unload_min setting still counts')
    json.dump({'model_sha256': hashes, 'port': 18181, 'load_timeout_s': 20}, open(os.path.join(ROOT, 'config.json'), 'w'))
    # ---------------------------------------------------------------- the hold time is worked out from measurements
    PR, PL = os.path.join(T, 'policy root'), os.path.join(T, 'policy log'); os.makedirs(PR); os.makedirs(PL)
    PE = {'LOCAL_MODEL_ROOT': PR, 'LOCAL_MODEL_LOG': PL}
    def pol(): return lp('status', extra_env=PE)[1]
    out = pol(); ok('Hold after a job: 2 minutes (no load measured yet)' in out, 'hold: the most (2 minutes) until a load is measured')
    with open(os.path.join(PR, 'server-events.jsonl'), 'w') as fh:
        for _ in range(3): fh.write(json.dumps({'type': 'load', 'seconds': 5, 'load_power_w': 110, 'rest_power_w': 10}) + '\n')
        fh.write(json.dumps({'type': 'unload', 'idle_power_w': 14, 'power_after_w': 10}) + '\n')
    out = pol(); ok('Hold after a job: 50 seconds' in out and 'break-even' in out, 'hold: break-even of reload energy and hold power (500 J / 10 W = 50 s)')
    from datetime import datetime as _dt, timezone as _tz
    def jobs(gap):
        with open(os.path.join(PL, 'jobs-2026-12.jsonl'), 'w') as fh:
            t = 1797480000.0
            for i in range(10):
                t += 2 + (gap if i else 0)
                fh.write(json.dumps({'type': 'job', 'id': f'p{i}', 'time': _dt.fromtimestamp(t, _tz.utc).isoformat().replace('+00:00', 'Z'), 'seconds': 2}) + '\n')
    jobs(20); out = pol(); ok('Hold after a job: 21 seconds' in out and 'last 9 gaps' in out, 'hold: jobs 20 s apart keep the model just long enough to catch the next one')
    jobs(1000); out = pol(); ok('Hold after a job: 10 seconds' in out, 'hold: jobs far apart unload almost at once')
    json.dump({'idle_unload_s': 45}, open(os.path.join(PR, 'config.json'), 'w'))
    out = pol(); ok('Hold after a job: 45 seconds (set in config.json)' in out, 'hold: a number in config.json fixes it')
    # the scoreboard skips log lines another agent wrote oddly
    logf = sorted(f for f in os.listdir(LOG) if f.startswith('jobs-'))[-1]
    with open(os.path.join(LOG, logf), 'a', encoding='utf-8') as fh:
        fh.write(json.dumps({'type': 'job', 'id': 'odd-1', 'job': 'summarize'}) + '\n')
        fh.write(json.dumps({'type': 'job', 'id': 'odd-2', 'job': 'summarize', 'time': 'yesterday'}) + '\n')
        fh.write(json.dumps({'type': 'check', 'job': 'odd-2', 'time': '2026-12-17T10:00:00Z', 'result': ['passed']}) + '\n')
    rc, out = lp('board'); ok(rc == 0 and 'Traceback' not in out, 'board skips job lines with no time or an odd result')
finally:
    json.dump({'model_sha256': hashes, 'port': 18181}, open(os.path.join(ROOT, 'config.json'), 'w')); lp('stop')
    shutil.copytree(LOG, os.path.join(HERE, 'last-run-log'), dirs_exist_ok=True) if os.environ.get('KEEP_LOG') else None
print(f'\n{"all passed" if not fails else f"{fails} failed"}')
sys.exit(1 if fails else 0)
