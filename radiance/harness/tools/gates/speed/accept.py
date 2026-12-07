#!/usr/bin/env python3
"""Measure MTP draft acceptance per prompt over a frozen corpus, C requests in flight.

WHY PER-REQUEST COUNTS. radiance puts each request's own `timings.draft_n` (drafts proposed) and
`timings.draft_n_accepted` in its reply (GUIDE 5.10), so a prompt's acceptance is exact at any concurrency;
the prompts no longer have to run one at a time (2026-10-19: C=1 took ~40 min a model for 360 prompts x 2
temperatures). Every model gets the same prompts in the same submission order at the same C.
TWO INSTRUMENTS. The sum of the replies' counts must equal the change of /metrics' draft_tokens_total and
draft_accepted_total over the whole run (read once before, and after the counters stop moving) -- exactly; a
mismatch fails the run (something else used the server, or the replies under-report).
STEPS. `steps` in a row is completion_tokens - draft_n_accepted: the prefill's first token plus one token a
decode step besides the accepted drafts. A step cut short by max_tokens can have accepted drafts that were not
returned, so it is an estimate (C=1 counters, 2026-10-19: 1-4 tokens a request); tokens/step is reported beside
acceptance, never instead of it.
REPEATS. --repeat-first N re-sends the first N prompts after all others: at temperature 0 it reports how many
come back with identical counts and text. Under concurrency the batch around a request differs, so changes are
reported, never failed. Repeats are excluded from the estimates. Stdlib only.
"""
import argparse
import collections
from decimal import Decimal, InvalidOperation
import hashlib
import http.client
import json
from pathlib import Path
import re
import sys
import threading
import time
import urllib.error
import urllib.request

COUNTERS = {'drafted': 'radiance:draft_tokens_total', 'accepted': 'radiance:draft_accepted_total',
            'steps': 'radiance:engine_steps_total'}


class Counters(dict):
    """Summed counters with their series retained to detect a masked engine reset."""


def parse_metrics(text):
    totals = Counters()
    totals.series = {}
    for key, name in COUNTERS.items():
        values = []
        for line in text.splitlines():
            match = re.fullmatch(re.escape(name) + r'(\{[^\n]*\})?\s+(\S+)(?:\s+\S+)?\s*', line)
            if match:
                try:
                    value = Decimal(match[2])
                    if not value.is_finite() or value < 0 or value != value.to_integral_value():
                        raise ValueError(f'{name}: invalid counter {match[2]}')
                    labels = tuple(sorted(re.findall(r'(\w+)="((?:[^"\\]|\\.)*)"', match[1] or '')))
                    series = (name, labels)
                    if series in totals.series:
                        raise ValueError(f'{name}: duplicate metric series')
                    totals.series[series] = int(value)
                    values.append(int(value))
                except InvalidOperation as e:
                    raise ValueError(f'{name}: invalid counter {match[2]}') from e
        if not values:
            raise ValueError(f'missing counter {name}')
        totals[key] = sum(values)
    return totals


def request(base, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, headers={'content-type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=600) as response:
            return response.read().decode('utf-8')
    except (OSError, http.client.HTTPException, UnicodeError) as e:
        raise ValueError(f'{path}: request error: {e}') from e


def digest(content):
    if content is None:
        content = ''
    if not isinstance(content, str):
        raise ValueError('response content must be text or null')
    return hashlib.sha256(content.encode('utf-8')).hexdigest()


def aggregate(rows):
    totals = {k: sum(r[k] for r in rows) for k in (*COUNTERS, 'completion_tokens')}
    return dict(n=len(rows), **totals,
                pooled_acceptance=totals['accepted'] / totals['drafted'] if totals['drafted'] else None,
                tokens_per_step=totals['completion_tokens'] / totals['steps'] if totals['steps'] else None)


def load_corpus(path, limit):
    corpus_bytes = Path(path).read_bytes()
    prompts, ids = [], set()
    for line in corpus_bytes.decode('utf-8').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row.get('id'), str) or not row['id'] or row['id'] in ids:
            raise ValueError(f"corpus duplicate/invalid id: {row.get('id')!r}")
        if not isinstance(row.get('category'), str) or not isinstance(row.get('messages'), list) or not row['messages']:
            raise ValueError(f"prompt {row['id']}: missing category/messages")
        ids.add(row['id'])
        prompts.append(row)
    prompts = prompts[:limit] if limit is not None else prompts
    if not prompts:
        raise ValueError('corpus has no selected prompts')
    return corpus_bytes, prompts


def settled_metrics(base, wait_s=10.0):
    """/metrics once the draft counters stop moving (a reply can arrive before its step's counters land)."""
    last = parse_metrics(request(base, '/metrics'))
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        time.sleep(0.5)
        now = parse_metrics(request(base, '/metrics'))
        if all(now[k] == last[k] for k in COUNTERS):
            return now
        last = now
    return last


def one(base, prompt, repeat, a):
    started = time.perf_counter()
    response = json.loads(request(base, '/v1/chat/completions',
                                  dict(messages=prompt['messages'], temperature=a.temperature,
                                       max_tokens=a.max_tokens, stream=False)))
    wall = time.perf_counter() - started
    usage, timings = response['usage'], response.get('timings') or {}
    completion = usage['completion_tokens']
    if not isinstance(completion, int) or isinstance(completion, bool) or completion <= 0:
        raise ValueError(f'completion_tokens must be positive, got {completion!r}')
    drafted, accepted = timings.get('draft_n', 0), timings.get('draft_n_accepted', 0)   # absent = none proposed
    if not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in (drafted, accepted)) or accepted > drafted:
        raise ValueError(f'bad draft counts draft_n={drafted!r} draft_n_accepted={accepted!r}')
    choice = response['choices'][0]
    message = choice['message']
    row = dict(id=prompt['id'], category=prompt['category'], repeat=repeat,
               prompt_tokens=usage['prompt_tokens'], cache_n=timings.get('cache_n'), completion_tokens=completion,
               finish_reason=choice['finish_reason'], drafted=drafted, accepted=accepted,
               steps=completion - accepted, content_sha256=digest(message.get('content')), wall_seconds=wall)
    for field in ('reasoning_content', 'reasoning'):
        if field in message:
            row[field + '_sha256'] = digest(message[field])
    return row


def run(a):
    corpus_bytes, prompts = load_corpus(a.corpus, a.limit)
    base = a.url.rstrip('/')
    schedule = [(p, False) for p in prompts] + [(p, True) for p in prompts[:a.repeat_first]]
    rows, errors, lock = [], [], threading.Lock()
    first = settled_metrics(base)
    work = iter(schedule)

    def worker(output):
        while True:
            with lock:
                if errors:
                    return
                item = next(work, None)
            if item is None:
                return
            prompt, repeat = item
            try:
                row = one(base, prompt, repeat, a)
            except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
                with lock:
                    errors.append(f"prompt {prompt['id']}{' (repeat)' if repeat else ''}: {e}")
                return
            with lock:
                row['done'] = len(rows)
                rows.append(row)
                output.write(json.dumps(row, sort_keys=True) + '\n')
                output.flush()

    with Path(a.out).open('w', encoding='utf-8') as output:
        threads = [threading.Thread(target=worker, args=(output,)) for _ in range(a.conc)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    last = settled_metrics(base)
    error = errors[0] if errors else None
    originals = [r for r in rows if not r['repeat']]
    controls = [r for r in rows if r['repeat']]
    lookup = {r['id']: r for r in originals}
    keys = ('drafted', 'accepted', 'content_sha256')
    identical = sum(all(r[k] == lookup[r['id']][k] for k in keys) for r in controls if r['id'] in lookup)
    sums = {k: sum(r[k] for r in rows) for k in ('drafted', 'accepted')}
    whole = {k: last[k] - first[k] for k in ('drafted', 'accepted')}
    consistency = dict(passed=whole == sums, replies_sum=sums, metrics_delta=whole,
                       metrics_steps_delta=last['steps'] - first['steps'])
    if error is None and not consistency['passed']:
        error = f'replies {sums} disagree with /metrics {whole} over the run'
    cats = collections.defaultdict(list)
    for row in originals:
        cats[row['category']].append(row)
    summary = dict(**aggregate(originals), corpus_sha256=hashlib.sha256(corpus_bytes).hexdigest(),
                   temperature=a.temperature, max_tokens=a.max_tokens, concurrency=a.conc,
                   complete=error is None and len(originals) == len(prompts), error=error,
                   per_category={k: aggregate(v) for k, v in sorted(cats.items())},
                   checks=dict(consistency=consistency,
                               finish_reasons=dict(collections.Counter(r['finish_reason'] for r in originals)),
                               determinism=dict(requested=a.repeat_first, n=len(controls), identical=identical,
                                                changed=len(controls) - identical, applicable=a.temperature == 0,
                                                fields=list(keys))))
    Path(a.out).with_suffix('.summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    if error:
        raise ValueError(error)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    for key in ('url', 'corpus', 'out'):
        ap.add_argument('--' + key, required=True)
    ap.add_argument('--temperature', type=float, required=True)
    ap.add_argument('--max-tokens', type=int, required=True)
    ap.add_argument('--limit', type=int)
    ap.add_argument('--repeat-first', type=int, default=0)
    ap.add_argument('--conc', type=int, default=1, help='requests in flight (each reply carries its own draft counts)')
    a = ap.parse_args(argv)
    if a.max_tokens <= 0 or (a.limit is not None and a.limit <= 0) or a.repeat_first < 0 or a.conc <= 0:
        ap.error('max-tokens/limit must be positive and repeat-first nonnegative')
    try:
        summary = run(a)
    except (OSError, ValueError) as e:
        print(f'accept: {e}', file=sys.stderr)
        return 1
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
