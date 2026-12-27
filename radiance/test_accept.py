"""Offline acceptance coverage: HTTP/counters, matched statistics, corpus and wiring."""
import argparse
import contextlib
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import threading
import unittest

try:
    import pytest
except ImportError:   # unittest discovery imports this pytest module too: skip it by name, do not error
    raise unittest.SkipTest("pytest is not installed (test_accept.py runs under pytest)")

SPEED = Path(__file__).resolve().parent / 'harness/tools/gates/speed'


def module(name):
    spec = importlib.util.spec_from_file_location(name, SPEED / (name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


accept = module('accept')
builder = module('build_accept_corpus')
compare = module('accept_compare')
summarize = module('summarize')


def test_metrics_multiple_engines_and_missing():
    text = '\n'.join(f'{name}{{model_name="m",engine="{engine}"}} {value}'
                     for name in accept.COUNTERS.values() for engine, value in [(0, 12), (1, 18)])
    assert accept.parse_metrics(text) == dict(drafted=30, accepted=30, steps=30)
    assert accept.parse_metrics('\n'.join(f'{name} 1e2' for name in accept.COUNTERS.values()))['steps'] == 100
    with pytest.raises(ValueError, match='draft_tokens_total'):
        accept.parse_metrics('')
    with pytest.raises(ValueError, match='invalid counter'):
        accept.parse_metrics(text.replace('12', 'NaN'))


@contextlib.contextmanager
def server(mode='normal'):
    class Handler(BaseHTTPRequestHandler):
        counters = dict(drafted=100, accepted=50, steps=20)
        posts = 0
        bodies = []

        def log_message(self, *args):
            pass

        def reply(self, text, status=200):
            self.send_response(status)
            self.end_headers()
            self.wfile.write(text.encode())

        def do_GET(self):
            assert self.path == '/metrics'
            self.reply('\n'.join(f'{name}{{engine="0"}} {self.counters[k]}\n{name}{{engine="1"}} 10'
                                 for k, name in accept.COUNTERS.items()))

        def do_POST(self):
            assert self.path == '/v1/chat/completions'
            self.bodies.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            type(self).posts += 1
            if mode == 'error':
                self.reply('deliberate request error', 500)
                return
            for k, n in dict(drafted=10, accepted=5, steps=3).items():
                self.counters[k] += n
            content = 'changed' if mode == 'changed' and self.posts == 3 else 'same'
            timings = dict(draft_n=9 if mode == 'under' else 10, draft_n_accepted=5)
            self.reply(json.dumps(dict(usage=dict(prompt_tokens=4, completion_tokens=0 if mode == 'zero' else 8),
                                       timings=timings,
                                       choices=[dict(message=dict(content=content, reasoning_content='reason'), finish_reason='length')])))

    http = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=http.serve_forever)
    thread.start()
    try:
        yield f'http://127.0.0.1:{http.server_port}', Handler
    finally:
        http.shutdown()
        thread.join()
        http.server_close()


def args(tmp_path, url, repeats=0, conc=1, n=2):
    corpus = tmp_path / 'corpus.jsonl'
    corpus.write_text(''.join(json.dumps(dict(id=f'p{i}', category='code', messages=[dict(role='user', content=f'prompt {i}')])) + '\n' for i in range(n)))
    return argparse.Namespace(url=url, corpus=str(corpus), temperature=0, max_tokens=256,
                              out=str(tmp_path / 'accept-t0.jsonl'), limit=None, repeat_first=repeats, conc=conc)


def test_live_client_consistency_and_changed_repeat(tmp_path):
    with server('changed') as (url, handler):
        a = args(tmp_path, url + '/', 2)
        summary = accept.run(a)
        assert len(handler.bodies) == 4
        assert handler.bodies[0] == dict(messages=[dict(role='user', content='prompt 0')], temperature=0, max_tokens=256, stream=False)
    rows = [json.loads(s) for s in Path(a.out).read_text().splitlines()]
    assert len(rows) == 4
    assert summary['n'] == 2  # controls excluded
    assert summary['pooled_acceptance'] == .5
    assert summary['tokens_per_step'] == 8 / 3
    assert summary['checks']['consistency']['passed']
    assert summary['checks']['consistency']['metrics_delta'] == dict(drafted=40, accepted=20)
    assert summary['checks']['determinism']['identical'] == 1
    assert summary['checks']['determinism']['changed'] == 1
    assert rows[0]['reasoning_content_sha256'] == hashlib.sha256(b'reason').hexdigest()
    assert summary['corpus_sha256'] == hashlib.sha256(Path(a.corpus).read_bytes()).hexdigest()
    assert json.loads(Path(a.out).with_suffix('.summary.json').read_text()) == summary


@pytest.mark.parametrize('mode,match', [('zero', 'completion_tokens'), ('error', 'HTTP Error 500')])
def test_client_failures_name_prompt_and_write_summary(tmp_path, mode, match):
    with server(mode) as (url, _):
        a = args(tmp_path, url)
        with pytest.raises(ValueError, match=f'prompt p0.*{match}'):
            accept.run(a)
    summary = json.loads(Path(a.out).with_suffix('.summary.json').read_text())
    assert not summary['complete']
    assert 'p0' in summary['error']


def test_replies_must_agree_with_metrics(tmp_path):
    with server('under') as (url, _):
        a = args(tmp_path, url)
        with pytest.raises(ValueError, match='disagree with /metrics'):
            accept.run(a)
    assert not json.loads(Path(a.out).with_suffix('.summary.json').read_text())['checks']['consistency']['passed']


def test_concurrent_client_counts_every_prompt_once(tmp_path):
    with server() as (url, handler):
        a = args(tmp_path, url, conc=4, n=13)
        summary = accept.run(a)
        assert handler.posts == 13
    rows = [json.loads(s) for s in Path(a.out).read_text().splitlines()]
    assert sorted(r['id'] for r in rows) == sorted(f'p{i}' for i in range(13))
    assert summary['checks']['consistency']['passed'] and summary['concurrency'] == 4
    assert summary['pooled_acceptance'] == .5


def synthetic(offset=0):
    return {f'p{i}': dict(id=f'p{i}', category='code' if i % 2 else 'prose', drafted=100 + i * 20,
                          accepted=(100 + i * 20) * (40 + i % 4 * 5 + offset) // 100,
                          completion_tokens=100, steps=50) for i in range(20)}


def test_paired_bootstrap_planted_difference_and_identical():
    result = compare.compare(dict(base=synthetic(), better=synthetic(5), same=synthetic()))
    pair = result['pairs'][0]
    assert pair['difference'] == pytest.approx(.05)
    assert pair['ci95']['low'] > 0
    assert pair['ci95']['defined_resamples'] == 10000
    identical = result['pairs'][1]
    assert identical['difference'] == 0
    assert identical['ci95']['low'] == identical['ci95']['high'] == 0
    assert result['models']['base']['tokens_per_step'] == 2
    assert result['per_category']['code']['n'] == 10
    assert 'mean prompt acceptance (secondary)' in compare.render(result)


def test_compare_cli_intersection_repeats_and_json(tmp_path, capsys):
    for name in ['base', 'better']:
        d = tmp_path / name / 'steps'
        d.mkdir(parents=True)
        rows = list(synthetic(5 if name == 'better' else 0).values())
        if name == 'better':
            rows = rows[1:]
        (d / 'accept-t07.jsonl').write_text('\n'.join(json.dumps(r) for r in rows + [dict(rows[0], repeat=True)]))
    out = tmp_path / 'result.json'
    assert compare.main([f'base={tmp_path / "base"}', f'better={tmp_path / "better"}', '--temp', 't07', '--json', str(out)]) == 0
    assert json.loads(out.read_text())['n'] == 19
    assert '95% paired CI' in capsys.readouterr().out


@pytest.fixture
def sources(tmp_path):
    ev = tmp_path / 'eval.json'
    ev.write_text(json.dumps([dict(id='one', kind='prose', prompt='shared'), dict(id='two', kind='code', prompt='code')]))
    bb = tmp_path / 'bb'
    bb.mkdir()
    (bb / 'chat.jsonl').write_text(json.dumps(dict(id='chat', category='chat', messages=[dict(role='user', content='shared')])) + '\n')
    im = tmp_path / 'imatrix.jsonl'
    rows = [dict(id=f'{cat}-{i}', category=cat, messages=[dict(role='system', content='keep system'), dict(role='user', content=f'{cat}-{i}')])
            for cat in ('translation', 'eval_reasoning', 'general') for i in range(50)]
    rows += [dict(id='excluded', category='general', messages=[dict(role='user', content='x' * 4001)])]
    im.write_text('\n'.join(json.dumps(r) for r in rows))
    return ev, bb, im


def test_corpus_determinism_filters_dedup_and_missing(tmp_path, sources, capsys):
    ev, bb, im = sources
    hashes = []
    for i in range(2):
        out = tmp_path / f'corpus{i}.jsonl'
        assert builder.main(['--eval-prompts', str(ev), '--betterbench', str(bb), '--imatrix', str(im), '--out', str(out)]) == 0
        hashes.append(hashlib.sha256(out.read_bytes()).hexdigest())
    assert hashes[0] == hashes[1]
    rows = [json.loads(s) for s in out.read_text().splitlines()]
    assert len(rows) == 122
    assert rows[-1]['messages'][0]['content'] == 'keep system'
    assert all(len(r['messages'][-1]['content']) <= 4000 for r in rows)
    assert builder.main(['--eval-prompts', str(tmp_path / 'missing'), '--betterbench', str(bb), '--imatrix', str(im), '--out', str(out)]) == 1
    assert 'missing' in capsys.readouterr().err


def test_accept_explicit_only_shell_selection():
    script = (SPEED / 'run_pass.sh').read_text()
    want = script[script.index('want() {'):script.index('\nif want accept;')]
    for steps, expected in [('all', 'no'), ('ident cstep2', 'no'), ('accept', 'yes'), ('all accept', 'yes'), ('accept-t0', 'no')]:
        code = want + '\nif want accept; then echo yes; else echo no; fi'
        result = subprocess.run(['bash', '-c', code], env={'SPEED_STEPS': steps}, text=True, capture_output=True, check=True)
        assert result.stdout.strip() == expected
    assert 'step "accept-$temp" 10800' in script


def test_accept_only_pass_summarize_and_gpulab_compare(tmp_path, capsys):
    from gpu_lab.radiance import gpulab
    (tmp_path / 'steps').mkdir()
    (tmp_path / 'pass.json').write_text(json.dumps(dict(verdict='valid', label='test')))
    (tmp_path / 'steps/accept-t0.summary.json').write_text(json.dumps(dict(complete=True, pooled_acceptance=.55, tokens_per_step=2.5, checks=dict(consistency=dict(passed=True)))))
    loaded = summarize.load_pass(str(tmp_path))
    assert loaded['metrics']['accept pooled % t0'] == pytest.approx(55)
    assert loaded['metrics']['accept tokens/step t0'] == 2.5
    assert gpulab.compare([str(tmp_path)]) == 0
    assert 'accept pooled % t0' in capsys.readouterr().out
