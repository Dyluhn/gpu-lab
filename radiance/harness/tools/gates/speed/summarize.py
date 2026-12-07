#!/usr/bin/env python3
"""summarize.py -- speed passes (run_pass.sh output dirs) -> one table, each number with its spread.

    summarize.py <pass dir>... [--all] [--json OUT.json]

One column per pass, then the median and the spread (max - min, and as % of the median) over the
passes whose verdict is `valid`; --all counts every pass that has the number. A pass that is not valid
is still shown, with its verdict, so a reader sees what was left out and why. A cstep2 level that the
script itself flagged (the running count moved, a prefill landed in the window, the level was never
reached) and a prefill rep that hit the prefix cache are not numbers: they print as `--` with the
reason in the notes. The spreads are the noise floors a later container is judged against.

MODEL-SHAPE FIELDS ARE OPTIONAL. The expert share of VRAM, the expert slab's slots and expert residency exist only
for a model with an expert plane: a dense model's log reports "experts 0 B" and an empty slab, and its /stats has no
"experts" key, so those rows are left out of its pass (not zero, not an error).

FLAGGED cstep2 LEVELS. STALLED: either card's clock sampler reads under 95% busy in [level start + 3 s,
+ 12 s] -- the stretch cstep2 samples -- because on this engine both cards sometimes idle together for
0.5-14 s inside a step with the host quiet, and one such stall in a 6 s window reads as a level several
percent slow. SPLIT: the level's C requests were admitted in more than one scheduler step (their
server-side ttft differ by >= 30 ms), which changes the batch for the whole level. A flagged value prints
with `*` and is left out of the second spread ("unflagged"). Level windows: cstep2 runs its levels back
to back and the server logs one 'req ... done ... <e2e>s' line per request in completion order -- after
ident.sh's 6 come the levels in the order they ran (pass.json cstep2_levels: 1 2 3 4 8 for gpu-lab's full mode,
1 8 16 for mtp; a pass from before that field: the order of its cstep2 output, less the levels it found busy) --
so a level lasts its longest e2e, and the few ms between levels are spread evenly over the cstep2 step's window
(checked against real per-level windows: 0.00 s error).

DISK-FLAGGED STEPS (P6, 2026-10-11). Where hostload.jsonl carries the server's own disk reads
(server_read_mb_s, its cgroup's io.stat), a measured number whose step window (a cstep2 level, fnpf-8k/24k,
fnconc, ttft-c1/c8) averaged more than DISK_FLAG_MBS of them is flagged "disk N MB/s" like a stall: weights
outside VRAM (an MoE model's streamed experts, a host pool) came off the drive through the page cache during the
measurement, which says more about cache warmth than about the container.

Python standard library only. From radiance-exl3 (Apache-2.0).
"""
import argparse
import json
import os
import re
import statistics

DISK_FLAG_MBS = 20.0   # orchestrator 2026-10-11: a measured step reading its container at > 20 MB/s mean is flagged

# ------------------------------------------------------------------ parsers (pure: text in, values out)


def parse_cstep2(text):
    """{C: {"ms": .., "tok_step": .., "accept": ..} or {"bad": reason}} from scripts/cstep2.sh output."""
    out = {}
    for line in text.splitlines():
        m = re.match(r"^(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)(.*)$", line)
        if m:
            c, tag = int(m.group(1)), m.group(7).strip()
            out[c] = {"bad": tag.lstrip("<- ")} if tag else \
                {"ms": float(m.group(5)), "tok_step": float(m.group(4)), "accept": float(m.group(6))}
            continue
        m = re.match(r"^C=(\d+) (busy|never reached)", line) or re.match(r"^(\d+)\s+(NO-STEPS)", line)
        if m:
            out[int(m.group(1))] = {"bad": m.group(2)}
    return out


def parse_fnpf(text):
    """(median tok/s over the reps, [reasons]) from scripts/fnpf.sh output; the warm rep is left out."""
    rates, why = [], []
    for m in re.finditer(r"^\s+(warm|rep \d+)\s+(\d+) tok\s+(\d+) cached\s+([\d.]+) s\s+([\d.]+) tok/s", text, re.M):
        if m.group(1) == "warm":
            continue
        if int(m.group(3)):
            why.append(f"{m.group(1)}: {m.group(3)} cached tokens")
            continue
        rates.append(float(m.group(5)))
    if not rates:
        why.append("no rep")
    return (statistics.median(rates) if rates else None), why


def parse_fnconc(text):
    """Means over the measured arms (the warm arm is discarded, as the script says) from fnconc.sh output."""
    arms = []
    pat = (r"^\s+(\S+)\s+decoders alone\s+([\d.]+) s\s+beside a prefill\s+([\d.]+) s\s+\(\s*([+-][\d.]+)%\)"
           r"\s+prefill\s+([\d.]+) s = (\d+) tok/s")
    for m in re.finditer(pat, text, re.M):
        if m.group(1) != "warm":
            arms.append([float(m.group(i)) for i in (2, 3, 4, 6)])
    if not arms:
        return None
    mean = [statistics.mean(a[i] for a in arms) for i in range(4)]
    return {"alone_s": mean[0], "beside_s": mean[1], "slowdown_pct": mean[2], "prefill_tok_s": mean[3]}


def parse_ident(text):
    """The six hashes, in order (temperature, question) from scripts/ident.sh output."""
    return [h for line in text.splitlines() if line.startswith("temp ") for h in line.split()[2:4]]


UNIT = {"B": 1, "KiB": 1 << 10, "MiB": 1 << 20, "GiB": 1 << 30, "TiB": 1 << 40}
SIZE = r"([\d.]+) (B|KiB|MiB|GiB|TiB)\b"


def parse_log(text):
    """The startup plan report: VRAM already held, expert/KV split, slab and pool slots per rank. radiance prints a
    size through one helper that picks its unit (812.00 MiB, 1.02 GiB, 0 B), so each is read with its unit and
    scaled: the held VRAM in MiB, the expert and KV shares in GiB."""
    size = lambda pat, per: [float(v) * UNIT[u] / UNIT[per] for v, u in re.findall(pat + SIZE, text, re.M)]
    # "mover: N slab slots (S shadow, K more kept free out of a loan), P pinned pool slots" since radiance 1.4.0;
    # "(S shadow)" alone before
    slots = {int(r): (int(a), int(b)) for r, a, b in
             re.findall(r"I\[(\d+)\] mover: (\d+) slab slots \(\d+ shadow[^)]*\), (\d+) pinned pool slots", text)}
    return {"held_mib": size(r"already held\s+", "MiB"), "experts_gib": size(r"^\s+experts\s+", "GiB"),
            "kv_gib": size(r"^\s+kv cache\s+", "GiB"), "slab_slots": slots}


def levels_ran(p, parsed):
    """The cstep2 levels that sent requests, in the order they ran: pass.json's cstep2_levels (run_pass.sh records
    SPEED_CSTEP2_LEVELS), else -- a pass from before that field -- the order of the cstep2 output. A level the
    script found busy sent nothing, so it is left out either way."""
    order = p.get("cstep2_levels") or list(parsed)
    return [c for c in order if (parsed.get(c) or {}).get("bad") != "busy"]


def cstep2_levels(log_text, window, levels):
    """{C: {"ttft": [s...], "window": (t0, t1) or None}} for cstep2's levels (`levels`, in the order they ran: see
    levels_ran) from the server's request log (see the module docstring); the window needs the cstep2 step's own
    (t0, t1)."""
    levels = list(levels)
    total = sum(levels)
    if not total:
        return {}
    done = re.findall(r"req \S+ done .*?(?:gen=(\d+) )?ttft=([\d.]+)s.* ([\d.]+)s$", log_text, re.M)
    # cstep2's requests all generate exactly MT tokens (ignore_eos); ident's 6 and a warm-up's (P6: 8K prefills
    # with gen=1, 128-token decodes) do not. Anchor on the first sum(levels) consecutive lines with one gen >= 500 --
    # counting "after ident's 6" mis-assigned every level of a pass that ran a warm-up (P6 2026-10-12: a 16 s C=1
    # level read as 2.6 s, so its STALLED flag sampled the wrong stretch). Without gen= (older logs): after ident's 6.
    gens = [int(g) if g else None for g, _, _ in done]
    i = next((k for k in range(len(gens) - total + 1) if gens[k] is not None and gens[k] >= 500
              and all(g == gens[k] for g in gens[k:k + total])), 6)
    done = [(t, e) for _, t, e in done]
    if len(done) < i + total:
        return {}
    out, durations = {}, []
    for c in levels:
        group = done[i:i + c]
        out[c] = {"ttft": [float(t) for t, _ in group], "window": None}
        durations.append(max(float(e) for _, e in group))
        i += c
    if window:
        t, gap = window[0], (window[1] - window[0] - sum(durations)) / len(levels)
        for c, dur in zip(levels, durations):
            out[c]["window"] = (t, t + dur)
            t += dur + gap
    return out


def residency(stats):
    """Expert residency from a /stats snapshot: resident fraction overall, its weakest layer, hit rate. None when
    the snapshot has no expert plane (a dense model's /stats has no "experts" key)."""
    e = stats.get("experts") or {}
    units, res = e.get("layer_units") or [], e.get("layer_resident") or []
    if not units:
        return None
    frac = [r / u for r, u in zip(res, units) if u]
    return {"resident_frac": sum(res) / sum(units), "weakest_layer_frac": min(frac),
            "hit_rate": (e["routed_res"] / e["routed"]) if e.get("routed") else None,
            "layer_resident": res}


def idle_share(rows, t0, t1, busy_below=95):
    """% of the clock samples inside [t0, t1] with the card under `busy_below` % busy. In a clean cstep2
    run both cards read ~100% busy throughout; a stretch where both drop together is the engine waiting
    on the host or a link (2026-10-11, base-p1: C=1 ran 9% slow with both cards at 45-100%)."""
    r = [x for x in rows if t0 <= x["t"] <= t1 and x.get("busy") is not None]
    return 100 * sum(x["busy"] < busy_below for x in r) / len(r) if r else None


def foreign_names(hostload, t0, t1, n=3):
    """The processes outside the server that used the most CPU inside [t0, t1], mean cores over the samples."""
    rows = [r for r in hostload if t0 <= r["t"] <= t1 and "top_foreign" in r]
    total = {}
    for r in rows:
        for name, cores in r["top_foreign"]:
            total[name] = total.get(name, 0.0) + cores
    return [(k, round(v / len(rows), 2)) for k, v in sorted(total.items(), key=lambda x: -x[1])[:n]] if rows else []


def clock_medians(rows, t0, t1):
    """Median sclk/mclk/power of the samples inside [t0, t1] with the card at least 50% busy."""
    r = [x for x in rows if t0 <= x["t"] <= t1 and (x.get("busy") or 0) >= 50]
    if not r:
        return None
    med = lambda k: statistics.median(x[k] for x in r if x.get(k) is not None)
    return {"sclk": med("sclk"), "mclk": med("mclk"), "power_w": med("power_w") if "power_w" in r[0] else None,
            "tj_max": max((x.get("tj_c") or 0) for x in r), "n": len(r)}


# ------------------------------------------------------------------ one pass dir -> {metric: value}


def read(path, default=""):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except FileNotFoundError:
        return default


def disk_rate(hostload, t0, t1):
    """Mean server disk read MB/s over [t0, t1], None when not recorded."""
    r = [x["server_read_mb_s"] for x in hostload if "server_read_mb_s" in x and t0 <= x["t"] <= t1]
    return sum(r) / len(r) if r else None


def flag_disk(hostload, windows, levels, m, stalled, notes):
    """Record each measured step's server disk reads; flag a number whose step read more than DISK_FLAG_MBS."""
    cs = [int(k.rsplit("=", 1)[1]) for k in m if k.startswith("decode ms/step C=")]   # every level measured
    where = {f"decode ms/step C={c}": windows.get(f"cstep2-c{c}") or (levels.get(c) or {}).get("window") for c in cs}
    where.update({"prefill tok/s 8K": windows.get("fnpf-8k"), "prefill tok/s 24K": windows.get("fnpf-24k"),
                  "fnconc prefill tok/s beside 4 decoders": windows.get("fnconc"),
                  "TTFT p50 ms C=1": windows.get("ttft-c1"), "TTFT p50 ms C=8": windows.get("ttft-c8")})
    for key, w in where.items():
        rate = disk_rate(hostload, *w) if w and key in m else None
        if rate is None:
            continue
        m[f"server disk read MB/s ({key})"] = rate
        if rate > DISK_FLAG_MBS:
            stalled[key] = ", ".join(x for x in (stalled.get(key), f"disk {rate:.0f} MB/s") if x)
            notes.append(f"{key}: disk {rate:.0f} MB/s")


def load_pass(d):
    p = json.loads(read(os.path.join(d, "pass.json"), "{}") or "{}")
    if not p:
        raise SystemExit(f"summarize: {d} has no pass.json -- not a finished run_pass.sh pass")
    m, notes = {}, []
    steps = os.path.join(d, "steps")
    windows = {}
    for line in read(os.path.join(d, "windows.txt")).splitlines():
        n, t0, t1 = line.split()
        windows[n] = (float(t0), float(t1))
    log_text = read(os.path.join(d, "server.log"))
    clocks = {}
    for f in sorted(os.listdir(d)):
        mm = re.match(r"clocks-(.+)\.jsonl$", f)
        if mm:
            clocks[mm.group(1)] = [json.loads(x) for x in read(os.path.join(d, f)).splitlines() if x.strip()]
    cstep2 = "".join(read(os.path.join(steps, f)) for f in sorted(os.listdir(steps)) if f.startswith("cstep2"))
    parsed = parse_cstep2(cstep2)
    levels = cstep2_levels(log_text, windows.get("cstep2"), levels_ran(p, parsed))
    stalled = {}
    for c, v in sorted(parsed.items()):
        if "bad" in v:
            notes.append(f"cstep2 C={c}: {v['bad']}")
            continue
        m[f"decode ms/step C={c}"] = v["ms"]
        w = windows.get(f"cstep2-c{c}") or (levels.get(c) or {}).get("window")
        why = []
        if w and sum(idle_share(rows, w[0] + 3, w[0] + 12) or 0 for rows in clocks.values()) > 0:
            why.append("stalled")
        if c in levels and max(levels[c]["ttft"]) - min(levels[c]["ttft"]) >= 0.03:
            why.append("split admission " + "/".join(f"{t:.2f}" for t in levels[c]["ttft"]))
        if w or c in levels:
            stalled[f"decode ms/step C={c}"] = ", ".join(why)
            if why:
                notes.append(f"cstep2 C={c}: " + ", ".join(why))
        m[f"tokens/step C={c}"] = v["tok_step"]
        m[f"MTP accept % C={c}"] = v["accept"]
    for k in ("8k", "24k"):
        rate, why = parse_fnpf(read(os.path.join(steps, f"fnpf-{k}.txt")))
        notes += [f"fnpf-{k} {w}" for w in why]
        if rate is not None:
            m[f"prefill tok/s {k.upper()}"] = rate
    fc = parse_fnconc(read(os.path.join(steps, "fnconc.txt")))
    if fc:
        m["fnconc prefill tok/s beside 4 decoders"] = fc["prefill_tok_s"]
        m["fnconc decoders' slowdown %"] = fc["slowdown_pct"]
        m["fnconc decoders alone s"] = fc["alone_s"]
    for c in (1, 8):
        t = json.loads(read(os.path.join(steps, f"ttft-c{c}.json"), "{}") or "{}")
        if t:
            m[f"TTFT p50 ms C={c}"] = t["p50_ms"]
    for temp in ("t0", "t07"):
        a = json.loads(read(os.path.join(steps, f"accept-{temp}.summary.json"), "{}") or "{}")
        if a:
            acceptance = a.get("pooled_acceptance")
            m[f"accept pooled % {temp}"] = 100 * acceptance if acceptance is not None else None
            m[f"accept tokens/step {temp}"] = a.get("tokens_per_step")
            if not a.get("complete") or not a.get("checks", {}).get("consistency", {}).get("passed"):
                notes.append(f"accept-{temp}: incomplete or counter consistency failed")
    log = parse_log(log_text)
    if log["held_mib"]:
        m["startup VRAM already held MiB"] = max(log["held_mib"])
    if log["experts_gib"] and log["experts_gib"][0] > 0:   # "experts 0 B": a dense model, no expert plane
        m["expert share of VRAM GiB/card"] = log["experts_gib"][0]
    for r, (slab, pool) in sorted(log["slab_slots"].items()):
        if slab:   # a dense model's mover has an empty expert slab: no row rather than a zero
            m[f"slab slots rank {r}"] = slab
    for name in ("ready", "ttft-c8"):
        st = json.loads(read(os.path.join(d, f"stats-{name}.json"), "{}") or "{}")
        res = residency(st)
        if res:
            m[f"experts resident % ({name})"] = 100 * res["resident_frac"]
            m[f"weakest layer resident % ({name})"] = 100 * res["weakest_layer_frac"]
            if name != "ready" and res["hit_rate"] is not None:
                m["routed-to-resident hit % (whole pass)"] = 100 * res["hit_rate"]
        if name != "ready" and st.get("draft_accept") is not None:
            m["MTP accept % (whole pass)"] = 100 * st["draft_accept"]
    level_windows = [windows[k] for k in windows if k.startswith("cstep2-c")]
    if level_windows and "cstep2" not in windows:
        windows["cstep2"] = (min(w[0] for w in level_windows), max(w[1] for w in level_windows))
    for card, rows in clocks.items():
        for step in ("cstep2", "fnpf-24k"):
            if step in windows:
                c = clock_medians(rows, *windows[step])
                if c:
                    m[f"{card} sclk MHz ({step})"] = c["sclk"]
                    m[f"{card} mclk MHz ({step})"] = c["mclk"]
        if "cstep2" in windows:
            m[f"{card} busy<95% share of cstep2 %"] = idle_share(rows, *windows["cstep2"])
    hostload = [json.loads(x) for x in read(os.path.join(d, "hostload.jsonl")).splitlines() if x.strip()]
    flag_disk(hostload, windows, levels, m, stalled, notes)
    if "cstep2" in windows:
        names = foreign_names(hostload, *windows["cstep2"])
        if names:
            notes.append("foreign CPU in cstep2: " + ", ".join(f"{k} {v}" for k, v in names))
    m["load1 start"], m["load1 end"] = p.get("load_start"), p.get("load_end")
    try:
        m["non-server CPU cores (mean)"] = float(p.get("foreign_cores_mean"))
    except (TypeError, ValueError):
        pass
    return {"dir": d, "label": p.get("label", os.path.basename(d)), "verdict": p.get("verdict"),
            "reasons": p.get("reasons", []), "digest": p.get("digest"), "flags": p.get("flags"),
            "ident": parse_ident(read(os.path.join(steps, "ident.txt"))), "metrics": m, "stalled": stalled,
            "notes": notes,
            "page_faults_at_stop": p.get("page_faults_at_stop")}


# ------------------------------------------------------------------ the table


def spread(values):
    """(median, max - min, % of the median) of the values, or None for fewer than two."""
    v = [x for x in values if x is not None]
    if len(v) < 2:
        return None
    med = statistics.median(v)
    return med, max(v) - min(v), (100 * (max(v) - min(v)) / med if med else float("nan"))


def summarize(passes, include_all=False):
    names = []
    for p in passes:
        names += [k for k in p["metrics"] if k not in names]
    counted = [p for p in passes if include_all or p["verdict"] == "valid"]
    rows = []
    for k in names:
        s = spread([p["metrics"].get(k) for p in counted])
        row = {"metric": k, "values": [p["metrics"].get(k) for p in passes],
               "stalled": [p["stalled"].get(k) for p in passes],
               "median": s[0] if s else None, "spread": s[1] if s else None, "spread_pct": s[2] if s else None}
        if any(p["stalled"].get(k) for p in counted):
            c = spread([p["metrics"].get(k) for p in counted if not p["stalled"].get(k)])
            row["unflagged"] = {"median": c[0], "spread": c[1], "spread_pct": c[2]} if c else None
        rows.append(row)
    idents = {tuple(p["ident"]) for p in counted if p["ident"]}
    return {"passes": [{k: p[k] for k in ("label", "verdict", "reasons", "digest", "flags", "notes", "ident",
                                           "page_faults_at_stop")} for p in passes],
            "counted": [p["label"] for p in counted], "rows": rows,
            "ident_identical": (len(idents) == 1) if idents else None}


def fmt(x):
    if x is None:
        return "--"
    return f"{x:.0f}" if abs(x) >= 1000 else f"{x:.2f}" if abs(x) >= 10 else f"{x:.3f}"


def render(s):
    out = []
    labels = [p["label"] for p in s["passes"]]
    out.append("| metric | " + " | ".join(labels) + " | median | spread | spread % |")
    out.append("|---" * (len(labels) + 4) + "|")
    pct = lambda x: "--" if x is None else f"{x:.2f}"
    for r in s["rows"]:
        vals = [fmt(v) + ("*" if st else "") for v, st in zip(r["values"], r["stalled"])]
        out.append(f"| {r['metric']} | " + " | ".join(vals) +
                   f" | {fmt(r['median'])} | {fmt(r['spread'])} | {pct(r['spread_pct'])} |")
        if "unflagged" in r:
            u = r["unflagged"] or {"median": None, "spread": None, "spread_pct": None}
            out.append(f"| ... unflagged only | " + " | ".join("" for _ in labels) +
                       f" | {fmt(u['median'])} | {fmt(u['spread'])} | {pct(u['spread_pct'])} |")
    out.append("")
    out.append("`*` flagged: STALLED (a card under 95% busy inside the level's sampled stretch) or SPLIT admission (see the docstring)")
    out.append(f"median and spread over: {', '.join(s['counted']) or 'no valid pass'}")
    for p in s["passes"]:
        why = f" ({'; '.join(p['reasons'])})" if p["reasons"] else ""
        out.append(f"- {p['label']}: {p['verdict']}{why}; ident {' '.join(h[:8] for h in p['ident']) or '--'}; "
                   f"page faults at stop {p['page_faults_at_stop']}" + "".join(f"; {n}" for n in p["notes"]))
    out.append(f"ident identical across the counted passes: {s['ident_identical']}")
    digests = {p["digest"] for p in s["passes"]}
    flags = {p["flags"] for p in s["passes"]}
    out.append(f"image digest(s): {', '.join(sorted(str(d) for d in digests))}")
    out.append("flags: " + (" || ".join(sorted(str(f) for f in flags)) +
                            ("   <-- PASSES DIFFER IN FLAGS" if len(flags) > 1 else "")))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("passes", nargs="+")
    ap.add_argument("--all", action="store_true", help="count passes whatever their verdict")
    ap.add_argument("--json")
    a = ap.parse_args()
    s = summarize([load_pass(d) for d in a.passes], a.all)
    print(render(s))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(s, f, indent=1)


if __name__ == "__main__":
    main()
