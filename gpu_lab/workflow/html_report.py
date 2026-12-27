"""Self-contained, script-free report. All displayed values come from the run summary."""

from __future__ import annotations

from html import escape
from pathlib import Path

LABELS = {
    "perf": "Performance comparison",
    "engine": "Inference engine",
    "compile": "Offline compilation",
    "verify": "GPU validation",
    "sol": "Modeled latency",
    "trace": "Trace analysis",
    "kld": "Output quality",
    "contract": "Server checks",
    "probe": "Device identity",
    "calibrate": "Calibration",
    "feedback": "Worker results",
    "lds": "Kernel resources",
    "tune": "Search space",
}
UNITS = {
    "max_p50_ms": ("Median latency", " ms"),
    "max_p95_ms": ("P95 latency", " ms"),
    "max_p99_ms": ("P99 latency", " ms"),
    "max_first_chunk_p95_ms": ("P95 first chunk", " ms"),
    "min_requests_per_s": ("Throughput", " requests/s"),
    "min_tokens_per_s": ("Output rate", " tokens/s"),
    "min_busy_pct": ("Busy time", "%"),
    "max_step_ms": ("Step time", " ms"),
    "max_floor_ms": ("Latency floor", " ms"),
    "max_kld_mean": ("Mean KL", ""),
    "max_kld_p99": ("P99 KL", ""),
    "min_top1_agreement": ("Top-1 agreement", ""),
    "min_valid_configurations": ("Valid configurations", ""),
}


def badge(verdict):
    label = verdict.replace("_", " ").capitalize()
    return f'<span class="badge {escape(verdict)}">{escape(label)}</span>'


def bar(label, value, maximum, unit, color="teal"):
    width = min(100, max(0, value / maximum * 100)) if maximum else 0
    return (
        f'<div class="bar"><span>{label}</span><span class="track" aria-hidden="true">'
        f'<span class="{color}" style="width:{width:.4f}%"></span></span>'
        f"<strong>{value:.4g}{unit}</strong></div>"
    )


def highlight(value, unit, context):
    return f'<div class="highlight"><b>{value}</b>{unit}<span>{context}</span></div>'


def chart(tool, m):
    """Different units stay on separate scales. The text carries the same information as each bar."""
    if not m:
        return ""
    if tool == "sol":
        floor = m["floor_ms"]
        head = highlight(f"{floor:.4g}", "ms", f"{escape(str(m['bound']))}-bound floor")
        bars = []
        for key, label, color in (
            ("memory", "Memory", "blue"),
            ("compute", "Compute", "teal"),
            ("link", "Link", "blue"),
            ("host", "Host", "teal"),
            ("dispatch", "Dispatch", "blue"),
        ):
            if value := m.get(key + "_ms"):
                bars.append(bar(label, value, floor, " ms", color))
        return head + "".join(bars)
    if tool == "trace":
        busy = m["busy_pct"]
        head = highlight(f"{busy:.1f}", "%", "busy" if m["ranks"] == 1 else "minimum busy across ranks")
        avg = f"<strong>{m['step_ms']:.4g} ms/step</strong>" if "step_ms" in m else ""
        ranks = "1 rank" if m["ranks"] == 1 else f"{m['ranks']} ranks"
        facts = f'<div class="facts"><span>{m["records"]:,} events · {ranks}</span>{avg}</div>'
        return head + bar("Idle", 100 - busy, 100, "%", "blue") + facts
    if tool == "kld":
        method = "Top-K estimate" if m["method"] == "topk_approx" else "Full vocabulary"
        head = highlight(f"{m['kld_mean']:.4g}", "", "mean KL divergence")
        facts = (
            f'<div class="facts"><span>{method} · {m["positions"]:,} positions</span>'
            f"<strong>P99 {m['kld_p99']:.4g}</strong></div>"
        )
        return head + bar("Top-1", m["top1_agreement"] * 100, 100, "%") + facts
    if tool == "perf":
        return (highlight(f"{m['achieved']} / {m['targets']}", "", "targets hit")
                + f'<div class="facts">{m["checked"]} / {m["workloads"]} workloads checked</div>')
    if tool == "engine":
        head = highlight(f"{m['p95_ms']:.4g}", "ms", "P95 request latency")
        facts = (
            f'<div class="facts"><span>{m["requests"]:,} requests · {escape(str(m["protocol"]))}</span>'
            f'<strong>{m["requests_per_s"]:.4g} requests/s</strong></div>'
        )
        if "tokens_per_s" in m:
            facts += f'<div class="facts">Output rate <strong>{m["tokens_per_s"]:.4g} tokens/s</strong></div>'
        if "first_chunk_p95_ms" in m:
            facts += f'<div class="facts">First chunk P95 <strong>{m["first_chunk_p95_ms"]:.4g} ms</strong></div>'
        if m["assertions"]:
            facts += (f'<div class="facts">Answers matched <strong>{m["assertions"] - m["mismatches"]:,}'
                      f' / {m["assertions"]:,}</strong></div>')
        return head + facts
    if tool == "contract":
        total = sum(m.values())
        return highlight(f"{m['pass']} / {total}", "", "checks passed")
    if tool == "tune":
        return highlight(f"{m['valid_configurations']} / {m['total_configurations']}", "", "valid configurations")
    if tool == "lds" and "peak_lds_bytes" in m:
        return highlight(f"{m['peak_lds_bytes']:,}", "B", "peak LDS per kernel")
    if tool == "calibrate":
        return highlight(f"{m['stream_gbps']:.4g}", "GB/s", "memory bandwidth")
    return ""


def limits(checks):
    lines = []
    for c in checks:
        name = c["name"]
        label, unit = UNITS[name]
        op = "≤" if name.startswith("max_") else "≥"
        factor = 1
        if name == "min_top1_agreement":
            unit, factor = "%", 100
        condition = f"{op} {c['limit'] * factor:.5g}{unit}"
        actual = f"{c['value'] * factor:.6g}{unit}"
        status = "pass" if c["passed"] else "fail"
        lines.append(f"<li><span>{label} {condition}</span><strong>{actual}</strong>{badge(status)}</li>")
    return '<ul class="limits">' + "".join(lines) + "</ul>" if lines else ""


def step_card(index, row):
    tool, status, name = row["tool"], row["verdict"], escape(row["name"])
    m = row.get("metrics", {})
    detail = escape(row.get("detail", "Skipped after an earlier step stopped the run."))
    panel = chart(tool, m)
    if (
        not panel
        or tool in {"contract", "lds", "perf"}
        or "floor_over_measured" in m
        or status == "incomplete"
        or (status != "pass" and not row.get("checks"))
    ):
        panel += f'<p class="message">{detail}</p>'
    header = (
        f'<div class="card-title"><div><div class="eyebrow">{index:02d} &nbsp; / &nbsp; {LABELS[tool]}</div>'
        f"<h2>{name}</h2></div>{badge(status)}</div>"
    )
    if status == "not_run":
        return f"<article>{header}{panel}</article>"
    facts = "".join(
        f"<dt>{escape(k)}</dt><dd>{value:.8g}</dd>"
        if isinstance(value, float)
        else f"<dt>{escape(k)}</dt><dd>{escape(str(value))}</dd>"
        for k, value in m.items()
    )
    checks = row.get("checks", [])
    label = "Details"
    if checks:
        label = f"{sum(c['passed'] for c in checks)} of {len(checks)} limits met"
    extra = f"<dl>{facts}</dl>" if facts else ""
    if tool == "trace" and m:
        extra += "<p>Busy time counts overlapping events once. Times per step include idle gaps.</p>"
    if tool == "kld" and m.get("method") == "topk_approx":
        extra += "<p>Top-K scoring ignores probability mass outside the union of reported tokens. KL can be understated.</p>"
    if tool == "sol":
        extra += "<p>Each bar shows time relative to the largest resource time for this step. That time sets the modeled floor.</p>"
    if "result" in row:
        extra += f'<a href="{escape(row["result"])}">Result JSON</a>'
        if tool == "perf":
            extra += f'<a href="steps/{name}/report.html">Performance report</a>'
        if tool == "verify":
            extra += f'<a href="steps/{name}/results/validation.json">Validation JSON</a>'
    extra += f'<a href="steps/{name}/stderr.log">Diagnostic log</a>'
    opened = " open" if status != "pass" or tool == "perf" else ""
    return (
        f'<article>{header}<div class="panel">{panel}</div><details{opened}><summary>{label}</summary>'
        f"{limits(checks)}{extra}</details></article>"
    )


def header(title, version, caption="Run report", extra_css=""):
    css = Path(__file__).with_name("report.css").read_text(encoding="utf-8") + extra_css
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'">
<title>{title} · GPU Lab</title>
<style>{css}</style>
</head>
<body>
<header><div class="wrap">
  <div class="brand"><svg viewBox="0 0 36 36" width="36" height="36" aria-hidden="true">
    <rect width="36" height="36" rx="9" fill="#102c38"/>
    <path stroke="#70e2c0" stroke-width="4" d="M10 26V18 M18 26V9 M26 26V13"/>
  </svg>GPU Lab</div><span>{caption}</span><span class="version">v{version}</span>
</div></header>
<main class="wrap">
"""


def html_report(data):
    title, version = escape(data["name"]), escape(data["version"])
    steps = data["steps"]
    checks = [c for row in steps for c in row.get("checks", [])]
    total = len(steps)
    passed = sum(row["verdict"] == "pass" for row in steps)
    applied = sum(c["passed"] for c in checks)
    count = f"{applied} / {len(checks)}" if checks else "None"
    started = escape(data["started"]).replace("T", " ").replace("+00:00", " UTC")
    note = ""
    if data["synthetic"]:
        note = '<p class="note"><b>Synthetic example</b> These numbers do not describe this machine.</p>'
    cards = "\n".join(step_card(i, row) for i, row in enumerate(steps, 1))
    digest = escape(data["workflow_sha256"])
    return header(title, version) + f"""  <div class="heading"><h1>{title}</h1>{badge(data["verdict"])}</div>
  {note}
  <div class="stats">
    <div><span>Steps passed</span><b>{passed} / {total}</b></div>
    <div><span>Limits met</span><b>{count}</b></div>
    <div><span>Elapsed</span><b>{data["elapsed_s"]:.3g} s</b></div>
    <div><span>Started</span><b>{started}</b></div>
  </div>
  <section aria-label="Workflow steps">{cards}</section>
  <footer><span>Workflow SHA-256 <code>{digest}</code></span><a href="run.json">Run JSON</a></footer>
</main>
</body></html>
"""
