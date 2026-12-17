"""harness.py: the quality loop around the local model. Used by local.py; standard library only.

The loop, for every job type:
  1. The job runs under that job type's rules file (instructions, lessons, check settings), with the closest
     answers Claude corrected before as worked examples, and must answer in a strict JSON shape.
  2. Python checks the answer against the source (quotes must be real, numbers must exist, names must match).
     A broken answer is sent back with the list of what broke, up to two more tries; then Claude does the job.
  3. Softer worries (a "decision" with no decision wording, a likely decision left out) are flagged for Claude's review.
  4. Claude reviews every answer before anyone sees anything. A fixed or rejected answer is saved with Claude's corrected
     version and a note on what was wrong: that pair becomes a worked example and a permanent test case.
  5. Claude then writes the lesson into the job type's rules. A new rules version is tested on every test case first
     and is adopted only if nothing that passed before now fails. Every version is kept and every change is logged.
  6. Until the lesson is written, that job type doesn't run again, so no job starts from the old rules.

Where things live (beside the job log, in Documents\\Claude Archive\\Local model log):
  rules\\<job type>\\rules.md                the rules in force          rules\\<job type>\\versions\\   every version, never deleted
  library\\pairs.jsonl                       each checked answer, with Claude's corrected version and note
  evalset\\<job type>\\<job id>.json          test cases made from Claude's corrections (the shipped cases sit beside local.py)
  scoreboard.json                           per job type quality over time (local.py board)
"""
import json, math, re, unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

BASE = ('You are doing one routine text job for Claude. Claude checks every answer against the source before anyone sees it, '
        'and every check is recorded. Use only the text given. Never invent facts, names, numbers or quotes. '
        'Copy quotes exactly, character for character. When you are not sure, say so in "unsure" instead of guessing. '
        'Answer only with JSON in the required shape.')

# ------------------------------------------------------------------ text helpers
def norm(s):
    s = unicodedata.normalize('NFKC', str(s)).replace('\u2019', "'").replace('\u2018', "'").replace('\u201c', '"').replace('\u201d', '"')
    s = s.replace('\u2013', '-').replace('\u2014', '-')
    return re.sub(r'\s+', ' ', s).strip().lower()

def in_source(quote, src_n):
    q = norm(quote).strip(' .-*')
    return len(q) >= 3 and q in src_n

NUM = re.compile(r'(?<![A-Za-z])\d+(?:[.,]\d+)*')

def numbers(s):
    """Every number in s. "1,450" counts as 1450 and also as 1 and 450, so a CSV row like "60,600" yields 60 and 600 too."""
    out = set()
    for m in NUM.findall(str(s)):
        for v in [m.replace(',', '')] + (m.split(',') if ',' in m else []):
            try:
                out.add(float(v))
            except ValueError:
                pass
    return out

def words(s):
    return re.findall(r'[a-z0-9]+', norm(s))

def overlap(a, b):
    x, y = set(words(a)), set(words(b))
    return len(x & y) / max(1, len(x | y))

def same_input(a, b):
    """The same source text, give or take a header or a line: the two would teach each other's answer."""
    a, b = norm(a), norm(b)
    if not a or not b:
        return False
    return a == b or (min(len(a), len(b)) > 40 and (a in b or b in a)) or overlap(a, b) >= 0.9

def same_quote(a, b):
    a, b = norm(a).strip(' .'), norm(b).strip(' .')
    return bool(a and b) and (a in b or b in a or overlap(a, b) >= 0.6)

def has_any(text, cue_words):
    t = ' ' + ' '.join(words(text)) + ' '
    return any(' ' + ' '.join(words(w)) + ' ' in t for w in cue_words if words(w))

def sentences(src):
    for ln in src.splitlines():
        ln = ln.strip().lstrip('-*#> ').strip()
        for s in re.split(r'(?<=[.!?])\s+(?=[A-Z])', ln):
            if len(s) >= 12:
                yield s

def schema_obj(props, required=None):
    return {'type': 'object', 'properties': props, 'required': required or list(props), 'additionalProperties': False}

S = {'type': 'string'}
UNSURE = {'type': 'array', 'items': S}

# ------------------------------------------------------------------ job types
# Each job type: what it is for, its JSON shape, its starting rules, one worked example, the checks, how it reads, how
# a test case is graded. Rules files grow from here; the code only holds what must never depend on the model.

def _settings_list(settings, key, default):
    v = settings.get(key)
    return [x.strip() for x in v.split(',') if x.strip()] if v else default

# ---- summarize: decisions, open questions, actions and information from notes, calls, transcripts, logs
SUM_KINDS = ['decision', 'open_question', 'action', 'info']

def sum_schema(opts):
    item = schema_obj({'kind': {'type': 'string', 'enum': SUM_KINDS}, 'text': S, 'quote': S, 'owner': S}, ['kind', 'text', 'quote'])
    return schema_obj({'items': {'type': 'array', 'items': item}, 'unsure': UNSURE})

def sum_check(ans, src, opts, settings):
    errors, flags = [], []
    src_n, src_nums = norm(src), numbers(src)
    dec_words = _settings_list(settings, 'decision_words', ['agreed', 'decided', 'decision', 'going with', 'go with', 'will', 'moves', 'instead of', 'chose', 'approved', 'confirmed', "that's the plan", 'the plan is', 'settled', 'locked in'])
    open_words = _settings_list(settings, 'open_words', ['open', 'tbd', 'unclear', 'not sure', 'pending', 'undecided', 'still', 'need to decide', 'leaning', 'not yet', "haven't", 'nobody took'])
    seen = {}
    for i, it in enumerate(ans['items'], 1):
        q = it['quote']
        if not in_source(q, src_n):
            errors.append(f'item {i}: the quote "{q[:80]}" is not in the source word for word. Copy the exact words.')
        extra = numbers(it['text']) - src_nums
        if extra:
            errors.append(f'item {i}: the number(s) {", ".join(sorted(str(int(x)) if x == int(x) else str(x) for x in extra))} are not in the source.')
        k = norm(q)
        if k in seen and seen[k] != it['kind']:
            errors.append(f'item {i}: the same quote is filed as both {seen[k]} and {it["kind"]}. Pick one.')
        seen[k] = it['kind']
        if it['kind'] == 'decision' and not has_any(q, dec_words):
            flags.append(f'item {i} is filed as a decision, but its words ("{q[:80]}") show no choice being made. Is it information?')
        if it['kind'] == 'open_question' and '?' not in q and not has_any(q, open_words):
            flags.append(f'item {i} is filed as an open question, but its words read as settled ("{q[:80]}").')
    quoted = [norm(it['quote']) for it in ans['items']]
    for s in sentences(src):
        if has_any(s, ['agreed', 'decided', 'we will', 'going with', 'approved']) and not any(same_quote(s, q) for q in quoted):
            flags.append(f'possible decision left out: "{s[:100]}"')
        if ('?' in s or has_any(s, ['still open', 'tbd', 'undecided'])) and not any(same_quote(s, q) for q in quoted):
            flags.append(f'possible open question left out: "{s[:100]}"')
    return errors, flags

def sum_render(ans, opts):
    heads = {'decision': 'Decisions', 'open_question': 'Still open', 'action': 'Actions', 'info': 'For information'}
    out = []
    for k in SUM_KINDS:
        its = [it for it in ans['items'] if it['kind'] == k]
        if its:
            out.append(f'## {heads[k]}')
            out += [f'- {it["text"]}' + (f' ({it["owner"]})' if it.get('owner') else '') + f'  \n  > {it["quote"]}' for it in its]
    if ans.get('unsure'):
        out += ['## Unsure'] + [f'- {u}' for u in ans['unsure']]
    return '\n'.join(out) or '(nothing found)'

def sum_grade(ans, gold, opts):
    why = []
    for k in ('decision', 'open_question'):
        want = [g['quote'] for g in gold['items'] if g['kind'] == k]
        got = [a['quote'] for a in ans['items'] if a['kind'] == k]
        for w in want:
            if not any(same_quote(w, g) for g in got):
                why.append(f'missed {k}: "{w[:60]}"')
        for g in got:
            if not any(same_quote(g, w) for w in want):
                why.append(f'wrongly filed as {k}: "{g[:60]}"')
    return not why, why

SUM_RULES = '''## Instructions
Sort what the source says into four kinds and quote the exact words for each item:
- decision: a choice the people made or settled ("we agreed", "we decided", "X moves to Y", "going with"). Something must have been chosen.
- open_question: something still undecided or unanswered ("still open", "TBD", a question nobody answered).
- action: a task someone must do, with the owner when the source names one.
- info: a fact, place, time, address, rule or reminder that nobody chose in this meeting.
Write "text" as one short plain sentence in your own words. "quote" is the exact words from the source that support it.
List every decision and every open question; leave out greetings and small talk.

## Lessons
- (trial job, Dec 16) "Parking for crew is in Lot C, validated." is information, not a decision: it states a fact nobody chose in the meeting. Logistics such as parking, addresses, door codes and call times stated as facts are info, however firm they sound.

## Check settings
decision_words: agreed, decided, decision, going with, go with, will, moves, instead of, chose, approved, confirmed, that's the plan, the plan is, settled, locked in
open_words: open, tbd, unclear, not sure, pending, undecided, still, need to decide, leaning, not yet, haven't, nobody took
'''

SUM_EXAMPLE = {
    'task': 'List every decision and every open question.',
    'input': 'Sync with the lighting crew\n- We decided to rent the haze machine from Stagecraft.\n- Doors open at 6 PM.\n- Still open: do we need a second follow spot?\n- Maria will send the cue sheet by Thursday.',
    'answer': {'items': [
        {'kind': 'decision', 'text': 'The haze machine will be rented from Stagecraft.', 'quote': 'We decided to rent the haze machine from Stagecraft.'},
        {'kind': 'info', 'text': 'Doors open at 6 PM.', 'quote': 'Doors open at 6 PM.'},
        {'kind': 'open_question', 'text': 'Whether a second follow spot is needed.', 'quote': 'Still open: do we need a second follow spot?'},
        {'kind': 'action', 'text': 'Send the cue sheet by Thursday.', 'quote': 'Maria will send the cue sheet by Thursday.', 'owner': 'Maria'}],
        'unsure': []}}

# ---- extract: rows and fields from tables, CSVs, emails, invoices; Python does every sum
AMOUNT = re.compile(r'[-\u2212]?\(?[-\u2212]?[$\u20ac\u00a3]?\s?\d[\d.,]*\)?')

def parse_amount(text):
    """One money or count value, as a person writes it: "-150", "(75)", "$1,200.50", "1.200,50", "1,234,567".
    Returns (value, None), or (None, why) when there's no number or it could be read two ways. Never guesses."""
    t = str(text).strip()
    m = AMOUNT.search(t)
    if not m:
        return None, 'no number'
    tok = m.group(0)
    neg = tok.lstrip().startswith(('-', '\u2212', '(')) or '(-' in tok or '(\u2212' in tok
    if tok.startswith('(') != tok.endswith(')'):
        neg = tok.lstrip().startswith(('-', '\u2212'))
    d = re.sub(r'[^\d.,]', '', tok)
    if not d or not d[0].isdigit():
        return None, 'no number'
    d = d.rstrip('.,')
    has_c, has_p = ',' in d, '.' in d
    if has_c and has_p:   # the separator that comes last is the decimal point
        dec = ',' if d.rfind(',') > d.rfind('.') else '.'
        th = '.' if dec == ',' else ','
        whole, frac = d.rsplit(dec, 1)
        if dec in whole or not re.fullmatch(r'\d{1,3}(\%s\d{3})*' % th, whole):
            return None, f'"{tok.strip()}" mixes separators in a way that could be read two ways'
        v = float(whole.replace(th, '') + '.' + frac)
    elif has_c or has_p:
        sep = ',' if has_c else '.'
        parts = d.split(sep)
        if len(parts) > 2:   # 1,234,567 or 1.234.567: thousands
            if not all(len(x) == 3 for x in parts[1:]) or len(parts[0]) > 3:
                return None, f'"{tok.strip()}" is not a number I can read for sure'
            v = float(''.join(parts))
        elif len(parts[1]) == 3 and parts[0] != '0':
            if sep == '.':   # 1.200 is 1.2 in the US and 1200 in much of Europe
                return None, f'"{tok.strip()}" could be read two ways (1.2 or 1200)'
            v = float(''.join(parts))   # 1,200: thousands
        else:
            v = float(parts[0] + '.' + parts[1])   # 12.5, 12,50: a decimal
    else:
        v = float(d)
    return (-v if neg else v), None

def source_amounts(src):
    """Every amount in the source, with its sign, read the same way as the answer's."""
    out = set()
    for m in AMOUNT.finditer(str(src)):
        tok = m.group(0)
        # a CSV row like "60,600" is also two fields, 60 and 600 (the sign stays with the first)
        for part in [tok] + (tok.split(',') if ',' in tok else []):
            v, _ = parse_amount(part)
            if v is not None:
                out.add(round(v, 6))
    return out

def ex_fields(opts):
    return [f.strip() for f in (opts.get('fields') or '').split(',') if f.strip()]

def ex_schema(opts):
    fs = ex_fields(opts)
    row = schema_obj({f: S for f in fs}) if fs else {'type': 'object', 'additionalProperties': S}
    return schema_obj({'rows': {'type': 'array', 'items': row}, 'unsure': UNSURE})

def ex_check(ans, src, opts, settings):
    errors, flags = [], []
    src_n, src_nums = norm(src), numbers(src)
    fs = ex_fields(opts)
    for r, row in enumerate(ans['rows'], 1):
        for f, v in row.items():
            v = str(v).strip()
            if not v:
                flags.append(f'row {r}: "{f}" is empty. Missing in the source, or missed?')
                continue
            nums = numbers(v)
            if nums and not nums <= src_nums:
                errors.append(f'row {r} "{f}": {v} is not a number in the source. Copy values; never compute them.')
            elif not nums and norm(v) not in src_n:
                errors.append(f'row {r} "{f}": "{v[:60]}" is not in the source word for word.')
        if fs and set(row) != set(fs):
            errors.append(f'row {r}: the fields must be exactly {", ".join(fs)}.')
    if opts.get('sum'):
        if opts['sum'] not in (fs or [opts['sum']]):
            errors.append(f'the field to add up, "{opts["sum"]}", is not one of the fields.')
        amounts = source_amounts(src)
        for r, row in enumerate(ans['rows'], 1):
            raw = str(row.get(opts['sum'], ''))
            v, why = parse_amount(raw)
            if v is None and why == 'no number':
                flags.append(f'row {r}: no number in "{opts["sum"]}", so it adds nothing to the total.')
            elif v is None:
                flags.append(f'row {r}: {why}, so the total is not added up.')
            elif round(v, 6) not in amounts:
                errors.append(f'row {r} "{opts["sum"]}": {raw.strip()} is not an amount in the source. Copy it exactly, sign included.')
    lines = [ln for ln in src.splitlines() if ln.count(',') >= 2 and not norm(ln).startswith(('total', 'sum', 'grand total'))]
    if len(lines) >= 3 and len(ans['rows']) not in (len(lines), len(lines) - 1):
        flags.append(f'the source has about {len(lines) - 1} data rows; the answer has {len(ans["rows"])}.')
    return errors, flags

def ex_total(ans, opts):
    """(total, None), or (None, why) when any value could be read two ways: then no total is given at all."""
    tot = 0.0
    for r, row in enumerate(ans['rows'], 1):
        v, why = parse_amount(row.get(opts['sum'], ''))
        if v is None and why != 'no number':
            return None, f'row {r}: {why}'
        tot += v or 0
    return round(tot, 2), None

def ex_render(ans, opts):
    rows = ans['rows']
    fs = ex_fields(opts) or (list(rows[0]) if rows else [])
    out = ['| ' + ' | '.join(fs) + ' |', '|' + '---|' * len(fs)]
    out += ['| ' + ' | '.join(str(r.get(f, '')).replace('|', '/') for f in fs) + ' |' for r in rows]
    if opts.get('sum'):
        t, why = ex_total(ans, opts)
        out += ['', f'**Total {opts["sum"]}: {int(t) if t == int(t) else t}** (added up by local.py, not by the model)' if t is not None
                else f'No total for {opts["sum"]}: {why}. Claude adds it up by hand.']
    if ans.get('unsure'):
        out += ['', 'Unsure:'] + [f'- {u}' for u in ans['unsure']]
    return '\n'.join(out)

def ex_grade(ans, gold, opts):
    def key(row):
        return tuple(sorted((f, tuple(sorted(numbers(v))) if numbers(v) else norm(v)) for f, v in row.items()))
    want, got = Counter(key(r) for r in gold['rows']), Counter(key(r) for r in ans['rows'])
    why = [f'missing or wrong row: {dict(k)}' for k in (want - got)] + [f'extra row: {dict(k)}' for k in (got - want)]
    return not why, why[:6]

EX_RULES = '''## Instructions
Copy each row the task asks for, one object per row, with exactly the fields asked for.
Copy every value exactly as the source writes it. Never work anything out: no sums, no conversions, no rounding.
If a value is missing in the source, leave it as an empty string and say which in "unsure".
A total row or a heading row in the source is not a data row.

## Lessons

## Check settings
'''

EX_EXAMPLE = {
    'task': 'List each invoice with its number, client and amount.', 'options': {'fields': 'number,client,amount', 'sum': 'amount'},
    'input': 'number,client,amount,status\n1041,Harbor Events,1200,paid\n1042,Delta Stage,,open\nTotal,,1200,',
    'answer': {'rows': [{'number': '1041', 'client': 'Harbor Events', 'amount': '1200'}, {'number': '1042', 'client': 'Delta Stage', 'amount': ''}],
               'unsure': ['Invoice 1042 has no amount in the source.']}}

# ---- rename-list: clear file names for a list of files
WIN_RESERVED = {'con', 'prn', 'aux', 'nul'} | {f'com{i}' for i in range(1, 10)} | {f'lpt{i}' for i in range(1, 10)}
SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._()&,'+-]*$")

def rn_schema(opts):
    return schema_obj({'renames': {'type': 'array', 'items': schema_obj({'old': S, 'new': S, 'why': S})}, 'unsure': UNSURE})

def ext(name):
    m = re.search(r'(\.[A-Za-z0-9]{1,5})$', name.strip())
    return m.group(1).lower() if m else ''

def rn_check(ans, src, opts, settings):
    errors, flags = [], []
    lines = [ln.strip() for ln in src.splitlines() if ln.strip()]
    olds, news = Counter(), Counter()
    for i, r in enumerate(ans['renames'], 1):
        old, new = r['old'].strip(), r['new'].strip()
        if not any(ln == old or ln.startswith(old + ' ') or ln.startswith(old + '\t') for ln in lines):
            errors.append(f'rename {i}: "{old[:60]}" is not a file name in the list. Copy the old name exactly, without its description.')
        olds[old] += 1
        news[new.lower()] += 1
        if ext(old) != ext(new):
            errors.append(f'rename {i}: "{new}" must keep the extension "{ext(old) or "(none)"}".')
        stem = new[:-len(ext(new))] if ext(new) else new
        if not SAFE_NAME.match(new) or new.endswith(('.', ' ')) or stem.lower() in WIN_RESERVED or len(new) > 120:
            errors.append(f'rename {i}: "{new[:60]}" is not a safe Windows file name (letters, digits, spaces, . _ - ( ) only, 120 characters at most).')
        if new == old:
            flags.append(f'rename {i}: the name did not change.')
    errors += [f'"{o}" appears {n} times; give each file one new name.' for o, n in olds.items() if n > 1]
    errors += [f'two files would both be called "{n}".' for n, k in news.items() if k > 1]
    if len(ans['renames']) != len(lines):
        errors.append(f'the list has {len(lines)} files; the answer renames {len(ans["renames"])}. Give every file exactly one new name.')
    return errors, flags

def rn_render(ans, opts):
    out = [f'- {r["old"]} -> **{r["new"]}**  ({r["why"]})' for r in ans['renames']]
    return '\n'.join(out + (['', 'Unsure:'] + [f'- {u}' for u in ans['unsure']] if ans.get('unsure') else []))

def rn_grade(ans, gold, opts):
    g = {norm(r['old']): r['new'] for r in gold['renames']}
    why = []
    for r in ans['renames']:
        want = g.get(norm(r['old']))
        if want is None:
            why.append(f'unexpected file "{r["old"]}"')
        elif overlap(r['new'], want) < 0.5:
            why.append(f'"{r["new"]}" is far from "{want}"')
    if len(ans['renames']) != len(g):
        why.append('not every file was renamed')
    return not why, why

RN_RULES = '''## Instructions
Give each file in the list one clear new name, built from its description: what it is, where or for whom, and when if known.
Keep the extension exactly; a file with no extension keeps none. Use words and spaces, no symbols beyond . _ - ( ).
Drop camera numbers, "final_FINAL", copy numbers like "(2)" and "untitled" once the description says what the file is.
Copy each old name exactly as listed, without the description in brackets.

## Lessons

## Check settings
'''

RN_EXAMPLE = {
    'task': 'Suggest a clear name for each file, keeping the extension.',
    'input': 'DSC_0091.JPG (rigging plot for the Hall A show)\nnotes (1).txt (packing list for the Boston trip)',
    'answer': {'renames': [{'old': 'DSC_0091.JPG', 'new': 'Hall A rigging plot.JPG', 'why': 'says what the photo shows'},
                           {'old': 'notes (1).txt', 'new': 'Boston trip packing list.txt', 'why': 'names the list and the trip'}], 'unsure': []}}

# ---- classify: one label per item from a fixed set
def cl_labels(opts):
    return [x.strip() for x in (opts.get('labels') or '').split(',') if x.strip()]

def cl_schema(opts):
    lab = {'type': 'string', 'enum': cl_labels(opts)} if cl_labels(opts) else S
    return schema_obj({'results': {'type': 'array', 'items': schema_obj({'item': S, 'label': lab, 'quote': S})}, 'unsure': UNSURE})

def cl_check(ans, src, opts, settings):
    errors, flags = [], []
    labs, src_n = cl_labels(opts), norm(src)
    if not labs:
        errors.append('classify needs --labels (the allowed labels, comma-separated).')
    for i, r in enumerate(ans['results'], 1):
        if labs and r['label'] not in labs:
            errors.append(f'result {i}: "{r["label"]}" is not one of: {", ".join(labs)}.')
        if not in_source(r['item'], src_n):
            errors.append(f'result {i}: the item "{r["item"][:60]}" is not in the source word for word.')
        if r['quote'] and not in_source(r['quote'], src_n):
            errors.append(f'result {i}: the quote is not in the source word for word.')
    return errors, flags

def cl_render(ans, opts):
    return '\n'.join(f'- **{r["label"]}**: {r["item"]}' for r in ans['results'])

def cl_grade(ans, gold, opts):
    g = {norm(r['item']): r['label'] for r in gold['results']}
    why = [f'"{r["item"][:50]}" got {r["label"]}, should be {g.get(norm(r["item"]))}' for r in ans['results'] if g.get(norm(r['item'])) != r['label']]
    if len(ans['results']) != len(g):
        why.append('not every item was labelled')
    return not why, why

CL_RULES = '''## Instructions
Give each item exactly one label from the allowed labels. Copy the item exactly as it appears.
"quote" is the exact words that decided the label. If no label fits well, pick the closest and say why in "unsure".

## Lessons

## Check settings
'''

CL_EXAMPLE = {
    'task': 'Label each email subject.', 'options': {'labels': 'booking,invoice,other'},
    'input': 'Hold for May 4-6 at McGonigle Hall?\nInvoice 26-0014 received\nYour weekly newsletter',
    'answer': {'results': [{'item': 'Hold for May 4-6 at McGonigle Hall?', 'label': 'booking', 'quote': 'Hold for May 4-6'},
                           {'item': 'Invoice 26-0014 received', 'label': 'invoice', 'quote': 'Invoice 26-0014'},
                           {'item': 'Your weekly newsletter', 'label': 'other', 'quote': 'newsletter'}], 'unsure': []}}

# ---- condense: test failures and long logs down to what failed and where
def cd_schema(opts):
    f = schema_obj({'test': S, 'error': S, 'where': S, 'quote': S})
    return schema_obj({'failures': {'type': 'array', 'items': f}, 'summary': S, 'unsure': UNSURE})

def cd_check(ans, src, opts, settings):
    errors, flags = [], []
    src_n, src_nums = norm(src), numbers(src)
    for i, f in enumerate(ans['failures'], 1):
        if not in_source(f['test'], src_n):
            errors.append(f'failure {i}: the test name "{f["test"][:60]}" is not in the log.')
        if not in_source(f['quote'], src_n):
            errors.append(f'failure {i}: the quote is not in the log word for word.')
        if f['where'] and not in_source(f['where'], src_n):
            flags.append(f'failure {i}: "{f["where"][:60]}" is not in the log word for word.')
    extra = numbers(ans['summary']) - src_nums - {float(len(ans['failures']))}
    if extra:
        errors.append('the summary has numbers that are not in the log: ' + ', '.join(str(x) for x in sorted(extra)))
    fails_in_log = len(re.findall(r'(?m)^(?:FAIL|FAILED|ERROR)\b', src))
    if fails_in_log and fails_in_log != len(ans['failures']):
        flags.append(f'the log has {fails_in_log} lines starting FAIL/ERROR; the answer lists {len(ans["failures"])} failures.')
    return errors, flags

def cd_render(ans, opts):
    out = [ans['summary'], ''] + [f'- **{f["test"]}**: {f["error"]}' + (f' ({f["where"]})' if f['where'] else '') + f'  \n  > {f["quote"]}' for f in ans['failures']]
    return '\n'.join(out)

def cd_grade(ans, gold, opts):
    w, g = {norm(f['test']) for f in gold['failures']}, {norm(f['test']) for f in ans['failures']}
    why = [f'missed {x}' for x in w - g] + [f'not a failure: {x}' for x in g - w]
    return not why, why

CD_RULES = '''## Instructions
List every failing test or error once: its name exactly as the log writes it, the error in a short plain sentence,
the file and line when the log gives them, and the exact log line as "quote". Leave out passing tests and noise.
"summary" says in one or two sentences how many failed and what they have in common, using only numbers in the log.

## Lessons

## Check settings
'''

CD_EXAMPLE = {
    'task': 'Condense this test run to what failed.',
    'input': 'test_parse ok\nFAIL test_total: expected 2480, got 2380 (jobs.py:41)\ntest_names ok\n3 tests, 1 failed',
    'answer': {'failures': [{'test': 'test_total', 'error': 'The total came out 100 short.', 'where': 'jobs.py:41',
                             'quote': 'FAIL test_total: expected 2480, got 2380 (jobs.py:41)'}],
               'summary': '1 of 3 tests failed: test_total.', 'unsure': []}}

# ---- commit-message: a commit message from a diff
def cm_schema(opts):
    return schema_obj({'subject': S, 'body': S})

def cm_check(ans, src, opts, settings):
    errors, flags = [], []
    subj = ans['subject'].strip()
    if not subj or len(subj) > 72:
        errors.append('the subject must be 1 to 72 characters.')
    if subj.endswith('.'):
        errors.append('the subject must not end with a full stop.')
    src_n = norm(src)
    for p in re.findall(r'[\w./-]+\.(?:py|js|ts|md|json|ps1|html|css|txt|yml|yaml|toml|sh)\b', ans['body'] + ' ' + subj):
        if norm(p) not in src_n:
            errors.append(f'"{p}" is not a file in the diff.')
    return errors, flags

def cm_render(ans, opts):
    return ans['subject'].strip() + ('\n\n' + ans['body'].strip() if ans['body'].strip() else '')

def cm_grade(ans, gold, opts):
    if overlap(ans['subject'], gold['subject']) >= 0.4:
        return True, []
    return False, [f'subject "{ans["subject"]}" is far from "{gold["subject"]}"']

CM_RULES = '''## Instructions
Write a commit message for the diff: a subject line in the imperative ("Add", "Fix"), 72 characters at most, no full stop,
then a body of one to four short lines on what changed and why. Name only files that are in the diff.

## Lessons

## Check settings
'''

CM_EXAMPLE = {
    'task': 'Write the commit message.',
    'input': 'diff --git a/jobs.py b/jobs.py\n-    total = sum(r.hours * r.rate for r in rows)\n+    total = sum(r.total for r in rows)',
    'answer': {'subject': 'Use each row\'s own total in the grand total', 'body': 'jobs.py added hours times rate, which missed overtime and minimums.'}}

JOBS = {
    'summarize': dict(what='decisions, open questions, actions and information from notes, calls, transcripts and logs',
                      schema=sum_schema, check=sum_check, render=sum_render, grade=sum_grade, rules=SUM_RULES, example=SUM_EXAMPLE, verify=True),
    'extract': dict(what='rows and fields from tables, CSVs, emails and invoices (use --fields; --sum adds up a field in Python)',
                    schema=ex_schema, check=ex_check, render=ex_render, grade=ex_grade, rules=EX_RULES, example=EX_EXAMPLE),
    'rename-list': dict(what='clear file names for a list of files with descriptions',
                        schema=rn_schema, check=rn_check, render=rn_render, grade=rn_grade, rules=RN_RULES, example=RN_EXAMPLE),
    'classify': dict(what='one label per item from a fixed set (use --labels)',
                     schema=cl_schema, check=cl_check, render=cl_render, grade=cl_grade, rules=CL_RULES, example=CL_EXAMPLE),
    'condense': dict(what='test failures and long logs, down to what failed and where',
                     schema=cd_schema, check=cd_check, render=cd_render, grade=cd_grade, rules=CD_RULES, example=CD_EXAMPLE),
    'commit-message': dict(what='a commit message from a diff',
                           schema=cm_schema, check=cm_check, render=cm_render, grade=cm_grade, rules=CM_RULES, example=CM_EXAMPLE),
    'text': dict(what='anything else, as plain text. No automatic checks, so Claude checks all of it and it never earns spot checks',
                 schema=None, check=None, render=None, grade=None, example=None,
                 rules='## Instructions\nDo the task in plain text or Markdown. Start any line you are not sure of with "Unsure:".\n\n## Lessons\n\n## Check settings\n'),
}

# ------------------------------------------------------------------ the decision versus information second look
VERIFY_SCHEMA = schema_obj({'kind': {'type': 'string', 'enum': SUM_KINDS}, 'why': S})
VERIFY_PROMPT = ('Look at one line from meeting notes and say what kind it is.\n'
                 'decision: the people chose or settled something in this meeting.\n'
                 'info: a fact, place, time or rule that nobody chose here, however firmly it is stated.\n'
                 'open_question: still undecided. action: a task someone must do.\n'
                 'Answer with JSON: {"kind": ..., "why": one short sentence}.')

# ------------------------------------------------------------------ rules files
def parse_rules(text):
    """Split a rules file into its parts. A rules file needs an Instructions part; Lessons and Check settings are optional."""
    parts, cur = {}, None
    for ln in text.splitlines():
        m = re.match(r'^##\s+(.+?)\s*$', ln)
        if m:
            cur = m.group(1).strip().lower(); parts[cur] = []
        elif cur:
            parts[cur].append(ln)
    if not '\n'.join(parts.get('instructions', [])).strip():
        raise ValueError('a rules file needs a "## Instructions" part with text in it')
    settings = {}
    for ln in parts.get('check settings', []):
        m = re.match(r'^\s*([a-z_]+)\s*:\s*(.*)$', ln)
        if m:
            settings[m.group(1)] = m.group(2).strip()
    return {'instructions': '\n'.join(parts['instructions']).strip(),
            'lessons': '\n'.join(parts.get('lessons', [])).strip(), 'settings': settings}

class Rules:
    """One folder per job type: rules.md (in force), versions\\vNNNN <date>.md (every version), never deleted."""
    def __init__(self, log_dir, job):
        self.dir = Path(log_dir) / 'rules' / job
        self.job = job

    def current(self):
        p = self.dir / 'rules.md'
        if not p.exists():
            self.dir.mkdir(parents=True, exist_ok=True)
            text = f'# Rules for {self.job}\n\n' + JOBS[self.job]['rules']
            self._save(text, 1)
            return 1, text
        text = p.read_text(encoding='utf-8')
        m = re.search(r'<!-- version (\d+) -->', text)
        return (int(m.group(1)) if m else 1), text

    def versions(self):
        return sorted((self.dir / 'versions').glob('v*.md'))

    def _save(self, text, version):
        text = re.sub(r'\s*<!-- version \d+ -->\s*$', '', text.rstrip()) + f'\n\n<!-- version {version} -->\n'
        vdir = self.dir / 'versions'; vdir.mkdir(parents=True, exist_ok=True)
        vp = vdir / f'v{version:04d} {datetime.now(timezone.utc):%Y-%m-%d %H%M%S}.md'
        vp.write_text(text, encoding='utf-8')
        tmp = self.dir / 'rules.md.tmp'; tmp.write_text(text, encoding='utf-8')
        tmp.replace(self.dir / 'rules.md')
        return vp

    def adopt(self, text):
        v, _ = self.current()
        parse_rules(text)
        return v + 1, self._save(text, v + 1)

def system_prompt(job, rules_text, opts):
    r = parse_rules(rules_text)
    out = [BASE, f'Job type: {job} ({JOBS[job]["what"]}).', r['instructions']]
    if r['lessons']:
        out.append('Lessons from earlier jobs that Claude corrected. Follow every one:\n' + r['lessons'])
    if job == 'extract' and opts.get('fields'):
        out.append('Fields to copy for each row: ' + opts['fields'] + '.')
    if job == 'classify' and opts.get('labels'):
        out.append('Allowed labels: ' + opts['labels'] + '.')
    return '\n\n'.join(out), r['settings']

# ------------------------------------------------------------------ the example library and retrieval
class Library:
    """Every checked answer: the source, the model's answer, the answer Claude accepted or wrote, and Claude's note.
    skip leaves one job out, and skip_input every answer to the same input (or nearly the same): a test case must never
    see its own answer as a worked example, whichever job first produced that answer."""
    def __init__(self, log_dir, skip=None, skip_input=None):
        self.path = Path(log_dir) / 'library' / 'pairs.jsonl'
        self.skip = str(skip) if skip else None
        self.skip_input = skip_input if isinstance(skip_input, str) and skip_input.strip() else None

    def all(self):
        if not self.path.exists():
            return []
        out = {}
        for ln in self.path.read_text(encoding='utf-8', errors='replace').splitlines():
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            if isinstance(r, dict) and r.get('job_type') in JOBS and isinstance(r.get('id'), str) and isinstance(r.get('gold'), (dict, str)) \
                    and isinstance(r.get('input', ''), str) and isinstance(r.get('task', ''), str) and r['id'] != self.skip:
                out[r['id']] = r          # a job checked twice keeps its newest check
        if self.skip_input:
            out = {k: r for k, r in out.items() if not same_input(r.get('input', ''), self.skip_input)}
        return list(out.values())

    def add(self, pair):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, 'a', encoding='utf-8') as fh:
            fh.write(json.dumps(pair, ensure_ascii=False) + '\n')

    def nearest(self, job, task, text, k=2, max_chars=9000):
        """The closest checked answers of the same job type, corrected ones first among near-equals (they carry the lessons)."""
        pool = [p for p in self.all() if p['job_type'] == job and p.get('result') in ('passed', 'fixed', 'rejected')]
        if not pool:
            return []
        docs = [Counter(words(p.get('task', '') + ' ' + p.get('input', '')[:6000])) for p in pool]
        df = Counter(w for d in docs for w in d)
        n = len(docs)
        def vec(c):
            return {w: (1 + math.log(x)) * math.log((n + 1) / (df.get(w, 0) + 1) + 1) for w, x in c.items()}
        q = vec(Counter(words(task + ' ' + text[:6000])))
        qn = math.sqrt(sum(v * v for v in q.values())) or 1
        scored = []
        for p, d in zip(pool, docs):
            v = vec(d); vn = math.sqrt(sum(x * x for x in v.values())) or 1
            s = sum(q.get(w, 0) * x for w, x in v.items()) / (qn * vn)
            scored.append((s * (1.3 if p['result'] != 'passed' else 1.0), p['time'], p))
        scored.sort(key=lambda x: (-x[0], x[1]))
        out, used = [], 0
        for s, _, p in scored:
            size = len(p.get('input', '')) + len(json.dumps(p['gold']))
            if len(out) >= k or s <= 0.05:
                break
            if used + size <= max_chars:
                out.append(p); used += size
        return out

def example_messages(job, pairs, opts):
    msgs = []
    seed = JOBS[job].get('example')
    items = ([{'task': seed['task'], 'input': seed['input'], 'gold': seed['answer'], 'options': seed.get('options', {})}] if seed else [])
    items += [{'task': p['task'], 'input': p['input'], 'gold': p['gold'], 'options': p.get('options', {})} for p in pairs]
    for it in items:
        o = it.get('options') or {}
        extra = ''.join(f'\n{k.capitalize()}: {v}' for k, v in o.items() if v)
        msgs.append({'role': 'user', 'content': f'Task: {it["task"]}{extra}\n\n=== SOURCE ===\n{it["input"]}\n=== END ==='})
        msgs.append({'role': 'assistant', 'content': json.dumps(it['gold'], ensure_ascii=False) if isinstance(it['gold'], dict) else it['gold']})
    return msgs

# ------------------------------------------------------------------ one job, with checks, retries and the second look
RETRY_CHARS = 6000   # the most of a failed answer a retry sends back; run() in local.py leaves room for it

def run_job(job, task, text, opts, rules_text, library, ask, max_tokens):
    """ask(messages, schema, max_tokens, retry) -> (content, finish, usage). Returns the full record of the job."""
    spec = JOBS[job]
    system, settings = system_prompt(job, rules_text, opts)
    pairs = library.nearest(job, task, text) if library else []
    opt_lines = ''.join(f'\n{k.capitalize()}: {v}' for k, v in opts.items() if v)
    msgs = [{'role': 'system', 'content': system}] + example_messages(job, pairs, opts) + \
           [{'role': 'user', 'content': f'Task: {task}{opt_lines}\n\n=== SOURCE ===\n{text}\n=== END ==='}]
    rec = {'job_type': job, 'examples': [p['id'] for p in pairs], 'tries': [], 'tokens_in': 0, 'tokens_out': 0}
    schema = spec['schema'](opts) if spec['schema'] else None
    ans = None
    base = msgs   # each retry sends the job once plus only the latest failed try, so the prompt never grows past one retry
    for attempt in range(3):
        try:
            content, finish, usage = ask(msgs, schema, max_tokens, attempt)
        except Exception as ex:   # noqa: BLE001  a first call that fails is the caller's error to report
            if attempt == 0:
                raise
            rec['tries'].append({'errors': [f'the model could not answer the retry ({str(ex)[:200]})'], 'finish': None})
            break   # the job goes to Claude, with what was tried
        usage = usage or {}
        rec['tokens_in'] += usage.get('prompt_tokens') or 0; rec['tokens_out'] += usage.get('completion_tokens') or 0
        if schema is None:
            rec['tries'].append({'errors': [] if content.strip() else ['empty answer'], 'finish': finish})
            ans = content.strip()
            if ans:
                break
            continue
        errors = []
        if finish not in (None, 'stop'):
            errors.append(f'the answer was cut off ({finish}); give a shorter answer')
        try:
            cand = json.loads(content)
            if not isinstance(cand, dict):
                raise ValueError('not an object')
            for key in schema['required']:
                if key not in cand:
                    raise ValueError(f'"{key}" is missing')
        except ValueError as ex:
            errors.append(f'the answer is not valid JSON in the required shape ({ex})')
            cand = None
        flags = []
        if cand is not None:
            try:
                e2, flags = spec['check'](cand, text, opts, settings)
                errors += e2
            except (KeyError, TypeError, AttributeError) as ex:
                errors.append(f'the answer is missing a part of the required shape ({ex})')
        rec['tries'].append({'errors': errors, 'finish': finish})
        if not errors:
            ans = cand; rec['flags'] = flags
            break
        msgs = base + [{'role': 'assistant', 'content': content[:RETRY_CHARS]},
                       {'role': 'user', 'content': 'Your answer broke these rules:\n- ' + '\n- '.join(errors[:12]) +
                        '\nAnswer again with the whole corrected JSON. Change only what is wrong.'}]
    rec['escalated'] = ans is None or ans == ''
    rec['answer'] = ans
    if ans and spec.get('verify'):
        second = []
        for i, it in enumerate(ans['items'], 1):
            if it['kind'] != 'decision':
                continue
            try:
                content, finish, usage = ask([{'role': 'system', 'content': VERIFY_PROMPT},
                                              {'role': 'user', 'content': it['quote']}], VERIFY_SCHEMA, 200, 0)
            except Exception:   # noqa: BLE001  the answer is still good; this one item gets checked by hand
                second.append(f'item {i}: the second look could not run; check it by hand')
                continue
            usage = usage or {}
            rec['tokens_in'] += usage.get('prompt_tokens') or 0; rec['tokens_out'] += usage.get('completion_tokens') or 0
            try:
                v = json.loads(content)
                if not isinstance(v, dict):
                    raise ValueError('not an object')
                if v.get('kind') != 'decision':
                    second.append(f'item {i}: a second look calls it {v.get("kind")}, not a decision ({str(v.get("why", ""))[:100]})')
            except ValueError:
                second.append(f'item {i}: the second look did not answer; check it by hand')
        rec['flags'] = rec.get('flags', []) + second
    rec['rendered'] = (spec['render'](ans, opts) if spec['render'] and ans else (ans or ''))
    return rec

# ------------------------------------------------------------------ test cases
def load_cases(dirs, job=None):
    out = []
    for d in dirs:
        d = Path(d)
        if not d.is_dir():
            continue
        for p in sorted(d.rglob('*.json')):
            try:
                c = json.loads(p.read_text(encoding='utf-8'))
            except (OSError, ValueError):
                continue
            if isinstance(c, dict) and c.get('job_type') in JOBS and JOBS[c['job_type']]['grade'] and isinstance(c.get('gold'), dict) \
                    and isinstance(c.get('input'), str) and (job is None or c['job_type'] == job):
                c['_path'] = str(p); c.setdefault('id', p.stem)
                out.append(c)
    return out

def grade_case(case, rec):
    if rec['escalated'] or not isinstance(rec['answer'], dict):
        return False, ['failed its own checks three times']
    try:
        return JOBS[case['job_type']]['grade'](rec['answer'], case['gold'], case.get('options') or {})
    except (KeyError, TypeError) as ex:
        return False, [f'could not grade: {ex}']
