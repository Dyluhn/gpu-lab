"""Self-contained performance reports. Results and estimates stay visually separate."""

from __future__ import annotations

from fractions import Fraction
from html import escape
from pathlib import Path

from gpu_lab.workflow.html_report import bar, header

GOOD = {"gain", "protected", "improved", "proved"}
BAD = {"regression", "incorrect", "error"}
WORDS = {
    "improved": "Improved",
    "screened": "Screen only",
    "unstable": "Unstable",
    "drift": "Baseline drift",
    "shortfall": "Below target",
    "protected": "Within budget",
    "gain": "Target met",
    "not_run": "Not requested",
}


def pill(value):
    cls = "pass" if value in GOOD else "fail" if value in BAD else "incomplete"
    return f'<span class="badge {cls}">{escape(WORDS.get(value, value.capitalize()))}</span>'


def signed(x):
    return f"{x:+.3g}%" if x else "0%"


def metric_row(row):
    direction = row["direction"]
    anchor = Fraction(row["anchor_ratio"])
    changes = row["pair_gains_pct"]
    absolute = f"Absolute mark {float(Fraction(row['absolute_anchor'])):.6g}." if row["absolute_anchor"] else ""
    labels = "".join(f"<span>Pair {i} <b>{signed(x)}</b></span>" for i, x in enumerate(changes, 1))
    kind = "Target" if row["target"] else "Protect"
    tone = "bad" if row["status"] in BAD else "warn" if row["status"] not in GOOD else "good"
    if tone == "good" and row["gain_pct"] <= 0:
        tone = "neutral"
    return f"""<details class="metric {tone}">
    <summary>
      <span class="cell"><b>{escape(row["workload"])}</b><small>{escape(row["metric"])} · {kind}</small></span>
      <span class="numbers"><span>{row["baseline"]:.5g} → <b>{row["candidate"]:.5g}</b></span>
        <small>{direction.capitalize()} is better</small></span>
      <span class="delta"><b>{signed(row["gain_pct"])}</b><small>Worst {signed(row["worst_pct"])}</small></span>
      {pill(row["status"])}
    </summary>
    <div class="pairs">{labels}</div>
    <p>Each pair needs at least <b>{signed(row["required_pct"])}</b>.
    Tightest budget <b>{"≥" if direction == "higher" else "≤"} {row["budget"]:.6g}</b>.
    Median gain over the reference {signed(row["reference_gain_pct"])}.
    Best ratio including the reference {float(anchor):.6g}. {absolute}
    Reference drift {row["drift_pct"]:.3g}%.</p></details>"""


def estimate_card(item):
    base = item["current"]
    floor = base["floor_ms"]
    heading = (
        f'<div class="highlight"><b>{item["gap_ms"]:.4g}</b> ms <span>gap · at most {item["ceiling_speedup"]:.3g}×</span></div>'
        if item["consistent"]
        else '<p class="bad">Measurement below floor</p>'
    )
    scale = max(floor, item["measured_ms"], item["candidate_ms"])
    scales = "".join(
        bar(k.capitalize(), v, scale, " ms", "teal" if k == base["bound"] else "blue")
        for k, v in base["resources_ms"].items()
        if v > 0
    )
    options = []
    for opt in item["alternatives"]:
        x = opt["floor_reduction_pct"]
        label = "unchanged" if not x else f"{abs(x):.3g}% {'lower' if x > 0 else 'higher'}"
        if opt["exceeds_budget"] and item["consistent"]:
            label += " · over budget"
        options.append(
            f'<div class="facts"><span>{escape(opt["name"])}</span>'
            f"<strong>{opt['floor_ms']:.4g} ms · {label}</strong></div>"
        )
    budget = ""
    if item["consistent"]:
        budget = f'<div class="facts"><span>Tightest time budget</span><strong>{item["budget_ms"]:.5g} ms</strong></div>'
        if item["obstacles"]:
            changes = ", ".join(f"{escape(k)} by {v:.3g}%" for k, v in item["obstacles"].items())
            budget += f'<p class="notice">At the same rates, reduce work for {changes} or more to reach this budget.</p>'
    option_panel = (
        '<div class="alternatives"><b>Alternative floors</b>' + "".join(options) + "</div>" if options else ""
    )
    return f"""<article><div><div class="eyebrow">{escape(base["bound"])} bound</div>
    <h3>{escape(item["workload"])}</h3></div>
    <div>{heading}{bar("Reference", item["measured_ms"], scale, " ms", "ink")}
    {bar("Candidate", item["candidate_ms"], scale, " ms", "blue")}
    {scales}</div>
    <div class="facts"><span>Modeled floor</span><strong>{floor:.5g} ms</strong></div>
    {budget}{option_panel}<p class="message">{escape(item["idea"])}</p></article>"""


def paths_panel(paths, target_count):
    if not paths:
        return ""
    cards = []
    for path in paths:
        count = len(path["lower_targets"])
        rows = []
        for key, label in (
            ("lower", "Lower floor"),
            ("unchanged", "Unchanged"),
            ("higher", "Higher floor"),
            ("over_budget", "Over budget"),
            ("unpriced", "Unpriced"),
        ):
            if names := path[key]:
                rows.append(
                    f'<div class="facts"><span>{label}</span><strong>{escape(", ".join(names))}</strong></div>'
                )
        cards.append(
            f"<details><summary>{escape(path['name'])} · lower floor on "
            f"{count} / {target_count} targets</summary>{''.join(rows)}</details>"
        )
    return (
        """<h2>Alternative calculations across workloads</h2>
    <p class="message">Expand a path to see where it lowers the modeled floor and where it could cost more.
    Targets count only when step time is their primary metric. Missing or inconsistent models stay unpriced.</p>
    <article class="matrix">"""
        + "".join(cards)
        + "</article>"
    )


def timeline(history):
    if not history:
        return ""
    entries = "".join(
        f'<li><a href="attempts/{escape(h["attempt"])}/report.html">{escape(h["candidate"])}</a>'
        f"<span>{escape(h['goal'])}</span><strong>{signed(h['worst_target_pct'])}</strong>"
        f"<time>{escape(h['started'][:19].replace('T', ' '))} UTC</time></li>"
        for h in reversed(history)
    )
    return f"""<h2>Accepted improvements</h2>
    <p class="message">Worst gain across targeted pairs at each acceptance. Select a build to review its evidence.</p>
    <article class="timeline"><ol>{entries}</ol></article>"""


def render(data, history=None):
    plan = data["plan"]
    title, version = escape(plan["name"]), escape(data["version"])
    caption = "Performance history" if history else "Performance check"
    css = Path(__file__).with_name("report.css").read_text(encoding="utf-8")
    start = header(title, version, caption, css)
    link = f"attempts/{escape(data['attempt'])}/" if history else ""
    proof = data["proof"]
    proof_status = (
        "Proved"
        if proof["status"] == "proved"
        else "Unverified"
        if proof["status"] == "unverified"
        else "Not run"
    )
    identity = " · ".join(f"{escape(k)} {escape(str(v))}" for k, v in plan["identity"].items())
    screens = (
        '<p class="notice">Screen only. A full comparison is required for acceptance.</p>'
        if data["mode"] == "screen"
        else ""
    )
    example = (
        "Client timings on synthetic cases."
        if plan["source"] == "engine"
        else "Example data for an offline walkthrough."
    )
    demo = f'<p class="note"><b>Synthetic example</b> {example}</p>' if plan["synthetic"] else ""
    rows = data["rows"]
    target_rows = [r for r in rows if r["target"]]
    n = sum(r["status"] == "gain" for r in target_rows)
    score = ""
    if len(target_rows) == len(plan["targets"]) and data["verdict"] not in (
        "incorrect",
        "error",
        "interrupted",
    ):
        limiting = min(target_rows, key=lambda r: r["worst_pct"])
        tone = "good" if limiting["status"] == "gain" else "warn"
        score = (
            f'<div class="score {tone}"><b>{signed(limiting["worst_pct"])}</b>'
            f"<span>Weakest target pair · {escape(limiting['key'])}</span></div>"
        )
    passed = sum(q["passed"] for q in data["checks"])
    protected = sum(r["status"] == "protected" for r in rows)
    required = sum(1 + len(w.get("guards", [])) for w in plan["workloads"].values()) - len(plan["targets"])
    body = "".join(metric_row(r) for r in rows)
    untested = ", ".join(map(escape, data["untested"]))
    missing = f'<p class="notice">Unmeasured workloads · {untested}</p>' if untested else ""
    correctness = "".join(
        f'<div class="facts"><span>{escape(q["workload"])}</span><strong>'
        f"{q['max_error']:.5g} {'≤' if q['passed'] else '>'} {q['limit']:.5g}</strong></div>"
        for q in data["checks"]
    )
    estimates = ""
    if data["estimates"]:
        cards = "".join(estimate_card(item) for item in data["estimates"])
        estimates = f"""<h2>Where time could be saved</h2>
        <p class="message">Gaps compare the reference to calibrated costs with perfect overlap. The candidate may change the work required.
        Alternative floors are hypotheses. Validate support, accuracy and speed on the same workload.</p>
        <section aria-label="Modeled estimates">{cards}</section>"""
    cert = ""
    if proof["status"] == "proved":
        cert = (
            f'<a href="{link}Performance.lean">Lean certificate</a>'
            f'<p class="message">Lean {escape(proof["version"])} checked the paired comparisons and conditional bounds. '
            "The measurements and resource assumptions are trusted inputs.</p>"
        )
    return (
        start
        + f"""<div class="performance">
    <div class="heading"><h1>{title}</h1>{pill(data["verdict"])}</div>{demo}
    <p class="message">{identity}</p>
    <div class="focus"><div><div class="eyebrow">Goal · {escape(plan["goal"])}</div>
    <h2>{escape(plan["baseline"])} → {escape(data["candidate"])}</h2>
    <p>{escape(data["reason"])} {escape(data["next_action"])}</p></div>
    <div class="dateline">{score}<time>{escape(data["started"][:19].replace("T", " "))} UTC</time></div></div>
    {screens}{missing}
    <div class="stats">
    <div><span>Targets hit</span><b>{n} / {len(plan["targets"])}</b></div>
    <div><span>Protected metrics</span><b>{protected} / {required}</b></div>
    <div><span>Correct workloads</span><b>{passed} / {len(plan["workloads"])}</b></div>
    <div><span>Lean verification</span><b>{proof_status}</b></div>
    </div>
    <h2>Measured performance</h2>
    <p class="message">Reference → candidate medians. Positive changes are better.
    Each pair must clear the best accepted ratio and any prior absolute mark. The stricter gain is shown.</p>
    <article class="matrix">{body}
    <details><summary>Correctness · largest error and limit</summary>{correctness}</details></article>
    {timeline(history)}
    {paths_panel(data.get("opportunities", []), len(plan["targets"]))}
    {estimates}
    <h2>Evidence</h2><article class="evidence">
    <div><a href="{link}measurements.json">Paired measurements</a><a href="{link}result.json">Decision JSON</a>{cert}</div>
    <p class="message">Suite SHA-256 <code>{escape(plan["suite_sha256"])}</code></p>
    <p class="message">Candidate SHA-256 <code>{escape(data["candidate_sha256"])}</code></p></article>
    </div><footer>GPU Lab · {caption}</footer></main></body></html>
"""
    )
