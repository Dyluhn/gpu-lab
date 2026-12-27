"""Pure rad-kbench Speed parsing and conservative per-op time floors."""
from dataclasses import dataclass
import math
import re

from gpu_lab.sol.ceilings import CeilingError


@dataclass(frozen=True)
class Row:
    op: str
    kernel: str
    library: str
    geometry: dict[str, str]
    device_us: float | None
    host_us: float | None
    ci_pct: float
    operands: str
    notes: str
    launch_floor_us: float
    # rad-kbench reads an input from memory only at this size or more (--bench-flush MIB / 32); smaller ones stay warm
    cold_bytes: float | None = None

    @property
    def host(self):
        return self.host_us is not None or (self.device_us is None and self.library in {"libavx", "libref"})

    @property
    def point_key(self):
        return "M" if "M" in self.geometry else "q_len" if "q_len" in self.geometry else "case"

    @property
    def point_value(self):
        # An op with no batch size (prefetch) is point 0, at no contract size, so it gets no speed cell.
        return int(self.geometry[self.point_key]) if self.point_key != "case" else 0


@dataclass(frozen=True)
class Speed:
    launch_floor_us: float
    rows: list[Row]


HEADER = ["op", "kernel", "library", "geometry", "device us", "host us", "min", "p90", "n", "±%",
          "MHz", "operands", "notes"]


def number(text, minimum=0):
    value = float(text)
    if not math.isfinite(value) or value < minimum:
        raise ValueError(f"invalid number {text}")
    return value


def operand_bytes(text):
    if text == "-":
        return None
    match = re.fullmatch(r"(\d+(?:\.\d+)?) (B|KiB|MiB|GiB|TiB)", text)
    if not match:
        raise ValueError(f"malformed operands {text}")
    return float(match[1]) * 1024 ** ("B", "KiB", "MiB", "GiB", "TiB").index(match[2])


def parse(text):
    """Refuse missing or malformed Speed evidence, with its source line."""
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if line == "## Speed"), None)
    if start is None:
        raise ValueError("line 1: missing ## Speed section")
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    launch, cold, header, separator, rows = None, None, False, False, []
    for i in range(start + 1, end):
        line = lines[i]
        try:
            if line.startswith("> launch floor"):
                match = re.match(r"> launch floor: (\d+(?:\.\d+)?) us a launch back to back in a batch,", line)
                if not match or launch is not None:
                    raise ValueError("malformed or duplicate launch-floor line")
                launch = number(match[1], 1e-300)
            elif line.startswith("> cold:"):
                match = re.search(r"inputs of (\d+(?:\.\d+)? (?:B|KiB|MiB|GiB)) or more", line)
                if not match or cold is not None:
                    raise ValueError("malformed or duplicate cold-rotation line")
                cold = operand_bytes(match[1])
            elif line.startswith("|"):
                columns = [s.strip() for s in line.split("|")[1:-1]]
                if not line.endswith("|") or len(columns) != len(HEADER):
                    raise ValueError("malformed Speed table")
                if not header:
                    if columns != HEADER:
                        raise ValueError("malformed Speed table header")
                    header = True
                elif not separator:
                    if any(not re.fullmatch(r":?-+:?", s) for s in columns):
                        raise ValueError("malformed Speed table separator")
                    separator = True
                else:
                    op, kernel, library, geometry, device, host, low, high, n, ci, mhz, operands, notes = columns
                    if launch is None:
                        raise ValueError("missing launch-floor line before Speed table")
                    if not re.fullmatch(r"`\w+`", op) or not re.fullmatch(r"`[^`]+`", kernel):
                        raise ValueError("malformed Speed op or kernel")
                    if not re.fullmatch(r"`\w+=\S+(?: \w+=\S+| \d+)*`", geometry):   # a list value: `sections=18 18`
                        raise ValueError("malformed Speed geometry")
                    pairs = []
                    for token in geometry[1:-1].split():
                        if "=" in token:
                            pairs.append(token.split("=", 1))
                        else:
                            pairs[-1][1] += " " + token
                    geometry = dict(pairs)
                    keys = [k for k in ("M", "q_len") if k in geometry]
                    if len(keys) > 1 or (keys and (not geometry[keys[0]].isdigit() or int(geometry[keys[0]]) < 1)):
                        raise ValueError("Speed row needs at most one positive M or q_len")
                    # A restore-dominated in-place case can print a negative time (restores subtracted from a batch
                    # they filled): no usable time, and its notes say why.
                    device, host = [None if s == "-" or float(s) <= 0 else number(s, 1e-300) for s in (device, host)]
                    if device is not None and host is not None:
                        raise ValueError("Speed row has both device and host time")
                    for s in (low, high, n, mhz):   # not used; a restore-dominated case's min can be negative
                        if s != "-":
                            number(s, -math.inf)
                    # A case timed once has no interval: rad-kbench prints `-` (CEILING_TOLERANCE_PCT still applies).
                    ci = 0.0 if ci == "-" else number(ci)
                    operand_bytes(operands)
                    if cold is None:
                        raise ValueError("missing cold-rotation line before Speed table")
                    rows.append(Row(op[1:-1], kernel[1:-1], library, geometry, device, host, ci,
                                    operands, notes, launch, cold))
            elif header and line.strip():
                raise ValueError("malformed Speed table row")
        except ValueError as exc:
            raise ValueError(f"line {i + 1}: {exc}: {line}") from exc
    if launch is None:
        raise ValueError(f"line {start + 1}: missing launch-floor line")
    if not header or not separator or not rows:
        raise ValueError(f"line {start + 1}: missing or empty Speed table")
    return Speed(launch, rows)


GATHER = {"embed_lookup": "n_embd", "gather_rows": "n", "scatter_rows": None, "kv_store": None}
# OPS.md: only elementwise operations and reductions have no compute term.
# qk_norm_rope_gate (OPS.md): a per-head RMS norm, RoPE and gate split into separate outputs.
MEMORY = {"add", "cast", "rmsnorm", "layernorm", "gdn_gated_rmsnorm", "rope_table", "sample_argmax",
          "qk_norm_rope_gate",
          "sample_pick", "sample_minp", "sample_topp", "sample_xtc"}
UNMODELLED = {"gdn_chunk_scan", "gdn_kkt_solve", "attn_dense", "rmsnorm_had_quant_i8g",
              "gated_had_quant_i8g", "gate_had_quant_i8g", "had_quant_act_i8g", "gdn_conv_prep",
              "sample_topk", "sample_logprobs", "sample_typical", "sample_dry", "sample_ngram_ban",
              "sample_merge_topk"}
DENSE = MEMORY | UNMODELLED | {"gemm_nt_q", "gemm_nt", "gemm_nt_bias", "logits_gemm", "attn_paged"}
WIDTH = {"bf16": 2, "f16": 2, "f32": 4, "i8": 1, "fp8": 1}


def floor(row, ceilings):
    """Return (microseconds, evidence), or (None, an op-specific reason)."""
    def missing(why):
        return None, f"{row.op}: {why}"

    if row.host:
        return missing("host row is not judged")
    if row.device_us is None:
        return missing(row.notes or "no device time")
    if "restore" in row.notes:
        return missing("in-place operands are restored before each launch and stay in the cache, "
                       "so the time is not a memory time")
    if row.op not in GATHER and row.op not in DENSE:
        return missing(f"no floor rule for op {row.op}")
    if row.op in GATHER and GATHER[row.op] is None:
        return missing("gathers part of a table; no byte model")
    # Without its compute term the floor is still a lower bound, so it can show a kernel is fast but not that one is
    # slow: the gate passes such a cell at the bar and leaves it untested below it (kernel_contract.speed_cells).
    partial = "compute term not modelled" if row.op in UNMODELLED else None
    g, flops, dtype, used = row.geometry, 0, None, {}
    try:
        if row.op in GATHER:
            if g.get("dtype") not in WIDTH:
                return missing(f"unknown dtype {g.get('dtype')}")
            # The rows read and their ids; the M written rows are left out, a small output a cache absorbs (an
            # embed_lookup of 128 rows measured 2.94 us, under a floor that counted the write).
            size = int(g["M"]) * int(g[GATHER[row.op]]) * WIDTH[g["dtype"]] + int(g["M"]) * 4
            source = "model"
        else:
            size, source = operand_bytes(row.operands), "operands"
            if size is None:
                return missing("no operand byte count")
        if row.op == "gemm_nt_q":
            dtype = "iu8" if g.get("dtype", "").startswith("i8a8") else None
            if dtype is None:
                return missing(f"no matrix ceiling for dtype {g.get('dtype')}")
            flops = 2 * int(g["M"]) * int(g["N"]) * int(g["K"])
        elif row.op in {"gemm_nt", "gemm_nt_bias", "logits_gemm"}:
            dtype = g.get("dtype")
            if dtype != "bf16":
                return missing(f"no matrix ceiling for dtype {dtype}")
            flops = (2 * int(g["M"]) * int(g["n_vocab"]) * int(g["n_embd"]) if row.op == "logits_gemm"
                     else 2 * int(g["M"]) * int(g["N"]) * int(g["K"]))
            if row.op == "logits_gemm":
                # A head may be stored quantised (logits_gemm_i8 reads int8 weights), so the math dtype is the
                # kernel's choice: the faster of the two peaks keeps the compute term a lower bound.
                dtype = ("bf16", "iu8")
        # Memory-only rules still refuse an explicitly unknown storage dtype.
        elif "dtype" in g and g["dtype"] not in WIDTH:
            return missing(f"unknown dtype {g['dtype']}")

        if ceilings is None:
            raise CeilingError("no --machine: measured calibration is required")

        def need(name):
            measured = ceilings.need(name)
            if not math.isfinite(measured.value) or measured.value <= 0:
                raise CeilingError(f"{name} in calibration must be positive and finite")
            used[name] = {"value": measured.value, "measured_at": measured.measured_at}
            return measured.value

        stream = need("stream_gbps")
        peaks = [need(f"matrix_tflops.{d}") for d in ((dtype,) if isinstance(dtype, str) else dtype or ())]
        compute_us = flops / (max(peaks) * 1e6) if peaks else 0
        if row.op == "attn_paged":
            width = WIDTH.get(g.get("kv_dtype"))
            if width is None:
                return missing(f"unknown dtype {g.get('kv_dtype')}")
            intensity = int(g["gqa"]) * int(g["q_len"]) * 4 / (2 * width)
            ridge = need("matrix_tflops.bf16") * 1000 / stream
            if intensity >= ridge:
                partial = f"compute-bound at q_len {g['q_len']}: its compute term needs the cases' context lengths"
        terms = {"launch": row.launch_floor_us, "bytes": size / (stream * 1000), "compute": compute_us}
        bound = max(terms, key=terms.get)
        # Bytes under the rotation threshold may come from cache: a bytes floor built on them may be above the true
        # one, so it can show a kernel is slow but not that one is fast (kernel_contract.speed_cells).
        warm = ("its operands total less than rad-kbench's rotation threshold, so they may be read from cache and "
                "the bytes floor may be above the true floor"
                if bound == "bytes" and source == "operands" and row.cold_bytes is not None
                and size < row.cold_bytes else None)
        return terms[bound], {"floor_us": terms[bound], "bound": bound, "bytes": size, "bytes_from": source,
                              "flops": flops, "ceilings": used, "launch_floor_us": row.launch_floor_us,
                              "partial": partial, "warm": warm}
    except CeilingError as exc:
        return missing(str(exc))
    except (KeyError, ValueError) as exc:
        return missing(f"missing or invalid floor geometry: {exc}")
