#!/usr/bin/env python3
"""Freeze diverse acceptance prompts as JSONL so every model sees identical text.

Sources are arguments; seed and source/file order are fixed. Sample imatrix records
before dropping exact duplicate message texts (including any system/history text).
No normalization or nonce is applied. Python standard library only.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import random
import sys

SEED = 20261019


def messages(value):
    if not isinstance(value, list) or not value:
        raise ValueError('messages must be a nonempty list')
    for m in value:
        if not isinstance(m, dict) or m.get('role') not in ('system', 'user', 'assistant') or not isinstance(m.get('content'), str) or not m['content']:
            raise ValueError('invalid role/content in messages')
    return [{k: m[k] for k in ('role', 'content')} for m in value]


def records(path):
    try:
        return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()
                if s.strip() and not s.lstrip().startswith('#')]
    except (OSError, ValueError) as e:
        raise ValueError(f'{path}: {e}') from e


def build(eval_prompts, betterbench, imatrix):
    rows = []

    def add(obj, prefix, category, msgs):
        if not isinstance(obj.get('id'), str) or not obj['id'] or not isinstance(category, str) or not category:
            raise ValueError('missing/invalid id or category')
        rows.append(dict(id=prefix + obj['id'], category=category, messages=messages(msgs)))

    try:
        source = json.loads(eval_prompts.read_text(encoding='utf-8'))
        if not isinstance(source, list) or not source:
            raise ValueError('expected a nonempty JSON list')
        for obj in source:
            if obj.get('kind') not in ('prose', 'code'):
                raise ValueError(f"unexpected kind {obj.get('kind')!r}")
            add(obj, 'eval-', obj['kind'], [dict(role='user', content=obj['prompt'])])
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        raise ValueError(f'{eval_prompts}: {e}') from e
    try:
        files = sorted(betterbench.glob('*.jsonl'))
        if not files:
            raise ValueError('no category JSONL files')
        for path in files:
            source = records(path)
            if not source:
                raise ValueError(f'{path}: empty category')
            for obj in source:
                if obj.get('category') != path.stem:
                    raise ValueError(f'{path}: category does not match filename')
                add(obj, 'bb-', 'bb-' + obj['category'], obj['messages'])
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise ValueError(f'{betterbench}: {e}') from e
    try:
        pools = {cat: [] for cat in ('translation', 'eval_reasoning', 'general')}
        for obj in records(imatrix):
            if not isinstance(obj, dict) or not isinstance(obj.get('category'), str):
                raise ValueError('record lacks category')
            if obj['category'] not in pools:
                continue
            ms = messages(obj['messages'])
            if [m['role'] for m in ms] in (['user'], ['system', 'user']) and len(ms[-1]['content']) <= 4000:
                pools[obj['category']].append(obj)
        rng = random.Random(SEED)
        for cat, pool in pools.items():
            if len(pool) < 40:
                raise ValueError(f'{cat}: need 40 eligible records, found {len(pool)}')
            for i in sorted(rng.sample(range(len(pool)), 40)):
                obj = pool[i]
                add(obj, 'imatrix-', cat, obj['messages'])
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise ValueError(f'{imatrix}: {e}') from e
    seen, ids, kept = set(), set(), []
    for row in rows:
        if row['id'] in ids:
            raise ValueError(f"duplicate source id {row['id']}")
        ids.add(row['id'])
        text = tuple(m['content'] for m in row['messages'])
        if text not in seen:
            kept.append(row)
            seen.add(text)
    return kept


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    for name in ('eval-prompts', 'betterbench', 'imatrix', 'out'):
        ap.add_argument('--' + name, required=True, type=Path)
    a = ap.parse_args(argv)
    try:
        rows = build(a.eval_prompts, a.betterbench, a.imatrix)
        data = ''.join(json.dumps(r, ensure_ascii=False, separators=(',', ':')) + '\n' for r in rows).encode('utf-8')
        a.out.write_bytes(data)
    except (OSError, ValueError) as e:
        print(f'build_accept_corpus: {e}', file=sys.stderr)
        return 1
    print(json.dumps(dict(n=len(rows), categories=dict(sorted(collections.Counter(r['category'] for r in rows).items())),
                         sha256=hashlib.sha256(data).hexdigest(), out=str(a.out)), sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
