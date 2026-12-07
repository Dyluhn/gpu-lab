#!/usr/bin/env python3
"""Compare matched acceptance prompts with reproducible prompt-bootstrap intervals.

Resample prompt ids 10,000 times (seed 20261019), with the same draw for every
model and pair. CIs are percentile 95% intervals for pooled acceptance; repeats
are excluded. Tokens/step is total completion tokens / total scheduler steps.
The mean of per-prompt ratios is secondary; zero-draft ratios are undefined and
excluded from that mean. A CI reports its defined resample count.
CATEGORY ROWS. A category's name up to its first '-' is its group (the corpus's bb-chat, bb-code... are one
BetterBench group), and groups under --min-category-n prompts (default 20) are not printed: one prompt's
acceptance moves by up to ~14 points between two runs of the SAME model at temperature 0 (batch-dependent
numerics; 20 repeats, 2026-10-19), so a 3-4 prompt row is noise. Stdlib only.
"""
import argparse
import itertools
import json
from pathlib import Path
import random
import statistics
import sys

RESAMPLES = 10000
SEED = 20261019


def ratio(a, b):
    return a / b if b else None


def interval(values):
    values = sorted(v for v in values if v is not None)
    return dict(low=values[round(.025 * (len(values) - 1))] if values else None,
                high=values[round(.975 * (len(values) - 1))] if values else None,
                defined_resamples=len(values))


def load(directory, temp):
    path = directory / 'steps' / f'accept-{temp}.jsonl'
    if not path.is_file():
        path = directory / f'accept-{temp}.jsonl'
    rows = {}
    try:
        for line in path.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get('repeat', False):
                continue
            if not isinstance(r.get('id'), str) or r['id'] in rows:
                raise ValueError(f"duplicate/invalid prompt id {r.get('id')!r}")
            if not isinstance(r.get('category'), str):
                raise ValueError(f"prompt {r['id']}: missing category")
            for k in ('drafted', 'accepted', 'steps', 'completion_tokens'):
                if not isinstance(r.get(k), int) or isinstance(r[k], bool) or r[k] < 0:
                    raise ValueError(f"prompt {r['id']}: invalid {k}")
            if r['accepted'] > r['drafted']:
                raise ValueError(f"prompt {r['id']}: accepted exceeds drafted")
            rows[r['id']] = r
        if not rows:
            raise ValueError('no original prompts')
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise ValueError(f'{path}: {e}') from e
    return rows


def compare(runs):
    names = list(runs)
    ids = sorted(set.intersection(*(set(r) for r in runs.values())))
    if not ids:
        raise ValueError('no prompt ids common to all runs')
    for pid in ids:
        if len({runs[name][pid]['category'] for name in names}) != 1:
            raise ValueError(f'prompt {pid}: categories differ across runs')
    data = {name: [runs[name][pid] for pid in ids] for name in names}
    pairs = list(itertools.combinations(names, 2))
    samples = {name: [] for name in names}
    diffs = {pair: [] for pair in pairs}
    rng = random.Random(SEED)
    for _ in range(RESAMPLES):
        draw = [rng.randrange(len(ids)) for _ in ids]
        values = {}
        for name, rows in data.items():
            values[name] = ratio(sum(rows[i]['accepted'] for i in draw), sum(rows[i]['drafted'] for i in draw))
            samples[name].append(values[name])
        for a, b in pairs:
            diffs[a, b].append(values[b] - values[a] if values[a] is not None and values[b] is not None else None)
    models = {}
    for name, rows in data.items():
        means = [r['accepted'] / r['drafted'] for r in rows if r['drafted']]
        models[name] = dict(n=len(rows), available_n=len(runs[name]),
                            pooled_acceptance=ratio(sum(r['accepted'] for r in rows), sum(r['drafted'] for r in rows)),
                            ci95=interval(samples[name]),
                            tokens_per_step=ratio(sum(r['completion_tokens'] for r in rows), sum(r['steps'] for r in rows)),
                            mean_prompt_acceptance=statistics.mean(means) if means else None,
                            mean_prompt_n=len(means))
    pair_results = []
    for a, b in pairs:
        av, bv = models[a]['pooled_acceptance'], models[b]['pooled_acceptance']
        pair_results.append(dict(a=a, b=b, difference=bv - av if av is not None and bv is not None else None,
                                 ci95=interval(diffs[a, b])))
    group = lambda r: r['category'].split('-')[0]
    categories = {}
    for cat in sorted({group(r) for r in data[names[0]]}):
        cr = [r for r in data[names[0]] if group(r) == cat]
        categories[cat] = dict(n=len(cr), models={name: ratio(sum(r['accepted'] for r in rows if group(r) == cat),
                                                                            sum(r['drafted'] for r in rows if group(r) == cat))
                                                        for name, rows in data.items()})
    return dict(n=len(ids), prompt_ids=ids, resamples=RESAMPLES, seed=SEED, models=models,
                pairs=pair_results, per_category=categories)


def percent(value):
    return '--' if value is None else f'{100 * value:.3f}%'


def ci_text(ci):
    return f"[{percent(ci['low'])}, {percent(ci['high'])}]"


def render(result, min_n=20):
    out = ['| model | metric | value | 95% CI | tokens/step | n |', '|---|---|---|---|---|---|']
    for name, m in result['models'].items():
        tps = '--' if m['tokens_per_step'] is None else f"{m['tokens_per_step']:.4f}"
        out.append(f"| {name} | pooled acceptance | {percent(m['pooled_acceptance'])} | {ci_text(m['ci95'])} | {tps} | {m['n']} |")
        out.append(f"| {name} | mean prompt acceptance (secondary) | {percent(m['mean_prompt_acceptance'])} | | | {m['mean_prompt_n']} |")
    out += ['', '| pair (B - A) | difference (percentage points) | 95% paired CI (points) |', '|---|---|---|']
    for pair in result['pairs']:
        value = '--' if pair['difference'] is None else f"{100 * pair['difference']:.3f}"
        ci = pair['ci95']
        bounds = '--' if ci['low'] is None else f"[{100 * ci['low']:.3f}, {100 * ci['high']:.3f}]"
        out.append(f"| {pair['b']} - {pair['a']} | {value} | {bounds} |")
    names = list(result['models'])
    out += ['', '| category | n | ' + ' | '.join(names) + ' |', '|---|---|' + '---|' * len(names)]
    small = [cat for cat, row in result['per_category'].items() if row['n'] < min_n]
    for cat, row in result['per_category'].items():
        if row['n'] < min_n:
            continue
        out.append(f"| {cat} | {row['n']} | " + ' | '.join(percent(row['models'][name]) for name in names) + ' |')
    if small:
        out.append(f"Not shown (under {min_n} prompts): {', '.join(small)}")
    out += ['', f"Matched {result['n']} prompts; {result['resamples']} prompt resamples; seed {result['seed']}. Acceptance values are fractions in JSON."]
    return '\n'.join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('runs', nargs='+', help='NAME=DIR')
    ap.add_argument('--temp', default='t0', choices=('t0', 't07'))
    ap.add_argument('--json', type=Path)
    ap.add_argument('--min-category-n', type=int, default=20)
    a = ap.parse_args(argv)
    try:
        runs = {}
        for spec in a.runs:
            name, sep, directory = spec.partition('=')
            if not sep or not name or not directory or name in runs:
                raise ValueError(f'expected unique NAME=DIR, got {spec!r}')
            runs[name] = load(Path(directory), a.temp)
        result = compare(runs)
        result['temperature'] = a.temp
        print(render(result, a.min_category_n))
        if a.json:
            a.json.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    except (OSError, ValueError) as e:
        print(f'accept_compare: {e}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
