"""Integrity and score parity for Radiance reference files and per-token results."""

from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path

from gpu_lab.feedback.session import file_record, load_object, save


def teacher_identity(model, files, weights, pci):
    """Keep the settings that can change the answers alongside the recorded probabilities."""
    settings = {key: value for key, value in model.items() if key != "model"}
    return {
        "pci": pci,
        "runtime_sha256": files["runtime"]["sha256"],
        "plugins": {k: v["sha256"] for k, v in files.items() if k.endswith(".so")},
        "model_edge_sha256": weights["edge_sha256"],
        "model_bytes": weights["bytes"],
        "settings_sha256": hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest(),
        "settings": {
            k: settings.get(k)
            for k in (
                "max-num-seqs",
                "max-num-batched-tokens",
                "max-model-len",
                "kv-cache-dtype",
                "tp",
                "num-speculative-tokens",
            )
        },
    }


def write_origin(path, files, identity):
    save(
        path / "feedback-origin.json",
        {"schema": 1, "files": {k: v["sha256"] for k, v in files.items()}, "teacher": identity},
    )


def compare_origin(path, files, current):
    origin = path / "feedback-origin.json"
    if not origin.exists():
        return {"status": "unknown", "reason": "reference has no recorded GPU Lab settings"}
    snapshot = file_record(origin)
    data = load_object(origin)
    if data.get("schema") != 1 or data.get("files") != {k: v["sha256"] for k, v in files.items()}:
        raise ValueError("reference files differ from their recorded hashes")
    files["reference/feedback-origin.json"] = snapshot
    teacher = data["teacher"]
    if not isinstance(teacher, dict) or set(teacher) != set(current):
        raise ValueError("incomplete reference identity")
    changes = [k for k in current if teacher[k] != current[k]]
    return {
        "status": "different" if changes else "matching",
        "differences": changes,
        "teacher_settings": teacher["settings"],
        "baseline_settings": current["settings"],
    }


def reference_files(path: Path):
    meta = load_object(path / "kld.json")
    fmt = meta["format"]
    if fmt not in {"radiance-kld-1", "radiance-kld-top-1"}:
        raise ValueError(f"unsupported reference format {fmt}")
    rows, vocab, top = meta["rows"], meta["n_vocab"], meta["top"]
    if not all(type(v) is int and v > 0 for v in (rows, vocab, top)) or top > vocab:
        raise ValueError("invalid reference dimensions")
    tokens = covered = 0
    for doc in meta["docs"]:
        size, start, row = doc["tokens"], doc["score_from"], doc["row0"]
        if not all(type(v) is int for v in (size, start, row)) or not 0 <= start < size - 1 or row != covered:
            raise ValueError("invalid or noncontiguous document in reference")
        tokens += size
        covered += size - start - 1
    if covered != rows:
        raise ValueError(f"reference documents cover {covered} positions, expected {rows}")
    full = fmt == "radiance-kld-1"
    sizes = {"tokens.i32": 4 * tokens, "rows.f32": (8 if full else 12) * rows, "top.bin": 8 * top * rows}
    if full:
        sizes["logp.f16"] = 2 * vocab * rows
    for name, size in sizes.items():
        if (path / name).stat().st_size != size:
            raise ValueError(f"{name} size mismatch for {rows} positions")
    files = {f"reference/{k}": file_record(path / k) for k in [*sizes, "kld.json"]}
    return files, {
        "positions": rows,
        "vocabulary": vocab,
        "format": fmt,
        "exact_top": top,
        "documents": len(meta["docs"]),
        "teacher": meta["model"],
    }


def scores(report: Path, expected: int):
    """Validate aggregate metrics against every little-endian four-float row."""
    data = load_object(report)
    overall = data["all"]
    rows = report.with_suffix(report.suffix + ".rows").read_bytes()
    if expected <= 0 or overall["positions"] != expected or len(rows) != expected * 16:
        raise ValueError("wrong number of score rows")
    divergences, delta, hits = [], 0.0, 0
    for i, values in enumerate(struct.iter_unpack("<4f", rows)):
        kl, nll_q, nll_p, hit = values
        if not all(map(math.isfinite, values)) or hit not in (0.0, 1.0):
            raise ValueError(f"non-finite or invalid score at position {i}")
        divergences.append(kl)
        delta += nll_q - nll_p
        hits += int(hit)
    divergences.sort()
    mean = math.fsum(divergences) / expected
    agreement = hits / expected
    # Radiance linearly interpolates between the two nearest order statistics.
    index = 0.99 * (expected - 1)
    lo, hi = int(index), math.ceil(index)
    quantile = divergences[lo] + (index - lo) * (divergences[hi] - divergences[lo])
    ratio, p99 = overall["ppl"]["ratio"], overall["kld"]["p99"]
    if not (
        math.isclose(overall["kld"]["mean"], mean, rel_tol=1e-6, abs_tol=1e-10)
        and math.isclose(overall["top1_agreement"], agreement, abs_tol=1e-8)
        and math.isclose(quantile, p99, rel_tol=1e-6, abs_tol=1e-10)
        and ratio > 0
        and math.isclose(math.log(ratio), delta / expected, rel_tol=1e-6, abs_tol=1e-9)
    ):
        raise ValueError("score report does not agree with its per-position results")
    return {
        "positions": expected,
        "mean_kl": mean,
        "p99_kl": p99,
        "top1_agreement": agreement,
        "ppl_ratio": ratio,
        "scores_sha256": hashlib.sha256(rows).hexdigest(),
    }, rows


def compare_rows(baseline: bytes, candidate: bytes):
    if not baseline or len(baseline) != len(candidate) or len(baseline) % 16:
        raise ValueError("score panels have different or invalid lengths")
    changes, first, max_delta = 0, None, 0.0
    for i in range(0, len(baseline), 16):
        a, b = baseline[i : i + 16], candidate[i : i + 16]
        if a == b:
            continue
        kl_a, _, ref_a, _ = struct.unpack("<4f", a)
        kl_b, _, ref_b, _ = struct.unpack("<4f", b)
        if ref_a != ref_b:
            raise ValueError(f"reference changed at position {i // 16}")
        changes += 1
        if first is None:
            first = i // 16
        max_delta = max(max_delta, abs(kl_a - kl_b))
    return {
        "different_positions": changes,
        "first_difference": first,
        "max_abs_delta_kl": max_delta,
        "verdict": "failed" if changes else "identical_scores",
        "reason": f"{changes} of {len(baseline) // 16} per-position score records differ",
    }
