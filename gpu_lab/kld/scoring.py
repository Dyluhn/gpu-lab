# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 gpu-lab contributors
"""Engine-agnostic KLD scoring of per-position token distributions, and the saved logprob formats.

Two methods, never mixed in one result:

  topk_approx  Each side gives only its top-K logprobs at a position. Both are put on the union of the two top-K
               sets: a token one side did not list gets that side's smallest listed logprob at that position (the
               most it could have had and still be left out), then each side is renormalised over the union. KLD is
               computed on those renormalised distributions. It is NOT full-vocabulary KLD: mass outside the union
               is ignored, so it can understate the true value, most where the tails differ.
  full_vocab   Each side gives full-vocabulary logits (.npz). KLD is exact up to float error.

Direction: KL(reference || candidate) = sum_t P_ref(t) * (log P_ref(t) - log P_cand(t)), per position; the mean and
the 99th percentile are over all scored positions of all prompts.

Saved JSONL, one record per position (only positions that have a distribution):
  {"prompt": i, "pos": j, "token": "<the token at position j>", "top": {"<token>": logprob, ...}}
`top` is the distribution the model gave for the token at position j (conditioned on tokens 0..j-1).

Saved .npz (needs numpy): for each prompt i, an array `logits_<i>` of shape [positions, vocab], and optionally an
integer array `tokens_<i>` of shape [positions] with the token id at each row, used to check alignment.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable

TOPK_CAVEAT = ("top-K approximation: both sides renormalised over the union of their top-K tokens, a token missing "
               "from one side floored at that side's smallest listed logprob; mass outside the union is ignored, so "
               "this is not full-vocabulary KLD and can understate it")
DIRECTION = "KL(reference || candidate)"


class KLDError(ValueError):
    """The two sides cannot be compared (misaligned tokens, missing logprobs, bad files)."""


# --- per-position math ---

def _logsumexp(values: Iterable[float]) -> float:
    values = list(values)
    top = max(values)
    return top + math.log(sum(math.exp(v - top) for v in values))


def topk_kld(reference: dict[str, float], candidate: dict[str, float]) -> float:
    """KL(reference || candidate) over the union of two top-K logprob maps, floored and renormalised (TOPK_CAVEAT)."""
    if not reference or not candidate:
        raise KLDError("a top-K distribution is empty")
    union = sorted(set(reference) | set(candidate))
    ref_floor, cand_floor = min(reference.values()), min(candidate.values())
    ref = {t: reference.get(t, ref_floor) for t in union}
    cand = {t: candidate.get(t, cand_floor) for t in union}
    ref_norm, cand_norm = _logsumexp(ref.values()), _logsumexp(cand.values())
    kld = 0.0
    for t in union:
        lp, lq = ref[t] - ref_norm, cand[t] - cand_norm
        kld += math.exp(lp) * (lp - lq)
    return max(kld, 0.0)  # non-negative in exact arithmetic; clamp rounding


def top1(distribution: dict[str, float]) -> str:
    """The most likely token; ties go to the smallest token string, so both sides break them the same way."""
    best = max(distribution.values())
    return min(t for t, lp in distribution.items() if lp == best)


def percentile(values: list[float], q: float) -> float:
    """Linear interpolation between closest ranks (numpy's default)."""
    ordered = sorted(values)
    if not ordered:
        raise KLDError("no positions to score")
    rank = (len(ordered) - 1) * q / 100
    low = math.floor(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def summarise(klds: list[float], agree: list[bool], method: str, **extra: Any) -> dict[str, Any]:
    if not klds:
        raise KLDError("no positions to score")
    if not all(math.isfinite(k) for k in klds):
        raise KLDError("non-finite KL divergence. Check the input distributions")
    result = {
        "method": method,
        "direction": DIRECTION,
        "kld_mean": sum(klds) / len(klds),
        "kld_p99": percentile(klds, 99),
        "kld_max": max(klds),
        "top1_agreement": sum(agree) / len(agree),
        "positions": len(klds),
    }
    if method == "topk_approx":
        result["caveat"] = TOPK_CAVEAT
    result.update(extra)
    return result


# --- top-K records: {(prompt, pos): (token, top)} ---

Records = dict[tuple[int, int], tuple[str, dict[str, float]]]


def score_topk(reference: Records, candidate: Records, top_k: int | None = None, **extra: Any) -> dict[str, Any]:
    """Score aligned top-K records. Every position must be on both sides with the same token."""
    missing = sorted(set(reference) ^ set(candidate))
    if missing:
        i, j = missing[0]
        side = "candidate" if (i, j) in reference else "reference"
        raise KLDError(f"prompt {i} position {j} has a distribution on one side only (missing from the {side}); "
                       f"{len(missing)} position(s) differ")
    klds, agree = [], []
    for key in sorted(reference):
        ref_token, ref_top = reference[key]
        cand_token, cand_top = candidate[key]
        if ref_token != cand_token:
            raise KLDError(f"prompt {key[0]} position {key[1]}: tokens differ (reference {ref_token!r}, candidate "
                           f"{cand_token!r}); KLD needs both sides on the same tokenisation")
        klds.append(topk_kld(ref_top, cand_top))
        agree.append(top1(ref_top) == top1(cand_top))
    if top_k is None:
        top_k = max(len(top) for _, top in [*reference.values(), *candidate.values()])
    return summarise(klds, agree, "topk_approx", top_k=top_k, prompts=len({i for i, _ in reference}), **extra)


def write_jsonl(path: str | Path, records: Records) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for (i, j), (token, top) in sorted(records.items()):
            f.write(json.dumps({"prompt": i, "pos": j, "token": token, "top": top}, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> Records:
    records: Records = {}
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise KLDError(f"{path}:{n}: not JSON ({exc.msg})") from None
            if not isinstance(rec, dict):
                raise KLDError(f"{path}:{n}: expected an object")
            i, j, token, top = rec.get("prompt"), rec.get("pos"), rec.get("token"), rec.get("top")
            if not (type(i) is int and type(j) is int and isinstance(token, str) and isinstance(top, dict)
                    and top):
                raise KLDError(f"{path}:{n}: expected {{\"prompt\": int, \"pos\": int, \"token\": str, "
                               f"\"top\": {{token: logprob}}}}")
            for t, lp in top.items():
                if isinstance(lp, bool) or not isinstance(lp, (int, float)) or not math.isfinite(lp) or lp > 1e-6:
                    raise KLDError(f"{path}:{n}: logprob of {t!r} is {lp!r}; logprobs are finite and at most 0")
            if (i, j) in records:
                raise KLDError(f"{path}:{n}: prompt {i} position {j} appears twice")
            records[(i, j)] = (token, {t: float(lp) for t, lp in top.items()})
    if not records:
        raise KLDError(f"{path}: no records")
    return records


# --- full-vocabulary logits (.npz) ---

def _numpy():
    try:
        import numpy
    except ImportError:
        raise KLDError("reading .npz logits needs numpy, which is not installed (pip install numpy); "
                       "saved JSONL top-K files work without it") from None
    return numpy


def score_npz(reference_path: str | Path, candidate_path: str | Path, **extra: Any) -> dict[str, Any]:
    np = _numpy()
    with np.load(reference_path) as ref_file, np.load(candidate_path) as cand_file:
        ref, cand = dict(ref_file), dict(cand_file)
    ref_keys = sorted(k for k in ref if k.startswith("logits_"))
    if not ref_keys:
        raise KLDError(f"{reference_path}: no logits_<prompt> arrays")
    if set(k for k in cand if k.startswith("logits_")) != set(ref_keys):
        raise KLDError("the two .npz files hold different prompts (logits_<i> arrays differ)")
    klds, agree = [], []
    for key in ref_keys:
        if any(arr.dtype.kind not in "fiu" for arr in (ref[key], cand[key])):
            raise KLDError(f"{key}: logits must be real numbers")
        a, b = ref[key].astype(np.float64), cand[key].astype(np.float64)
        if a.ndim != 2 or a.shape != b.shape:
            raise KLDError(f"{key}: shapes differ or are not [positions, vocab] (reference {a.shape}, "
                           f"candidate {b.shape})")
        if not all(a.shape) or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise KLDError(f"{key}: expected nonempty arrays of finite logits")
        if a.shape[1] != ref[ref_keys[0]].shape[1]:
            raise KLDError(f"{key}: vocabulary sizes differ across prompts")
        tokens = "tokens_" + key.removeprefix("logits_")
        for source in (ref, cand):
            if tokens in source and (source[tokens].shape != (len(a),) or source[tokens].dtype.kind not in "iu"):
                raise KLDError(f"{key}: expected one integer token id per position")
        if tokens in ref and tokens in cand and not np.array_equal(ref[tokens], cand[tokens]):
            row = int(np.argmax(ref[tokens] != cand[tokens]))
            raise KLDError(f"{key}: token ids differ at position {row}; KLD needs the same tokenisation")
        lp = a - np.logaddexp.reduce(a, axis=1, keepdims=True)
        lq = b - np.logaddexp.reduce(b, axis=1, keepdims=True)
        klds.extend(np.maximum((np.exp(lp) * (lp - lq)).sum(axis=1), 0.0).tolist())
        agree.extend((a.argmax(axis=1) == b.argmax(axis=1)).tolist())
    return summarise(klds, agree, "full_vocab", prompts=len(ref_keys), vocab=int(ref[ref_keys[0]].shape[1]), **extra)


def score_saved(reference_path: str | Path, candidate_path: str | Path) -> dict[str, Any]:
    """Compare two saved files: both JSONL (top-K) or both .npz (full vocabulary)."""
    ref_npz, cand_npz = Path(reference_path).suffix == ".npz", Path(candidate_path).suffix == ".npz"
    files = {"reference": str(reference_path), "candidate": str(candidate_path)}
    if ref_npz != cand_npz:
        raise KLDError("both saved files must be the same format: two .npz (full vocabulary) or two JSONL (top-K)")
    if ref_npz:
        return score_npz(reference_path, candidate_path, backend="saved", files=files)
    return score_topk(read_jsonl(reference_path), read_jsonl(candidate_path), backend="saved", files=files)
