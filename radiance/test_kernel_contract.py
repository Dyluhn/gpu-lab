"""CPU-only controls for the rad-kbench serving contract gate."""
from collections import Counter
import contextlib
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

try:
    from radiance import kernel_contract as kc
    from radiance import gpulab
except ModuleNotFoundError:
    import kernel_contract as kc
    import gpulab


ROOT = Path(__file__).resolve().parent
FIXTURES = ROOT / "fixtures" / "kbench"
SCRIPT = ROOT / "kernel_contract.py"
UNVERIFIED = {"gated_had_quant_i8g", "gdn_conv_prep", "gdn_conv_recurrent_update",
              "gemm_nt_q", "moe_gemm_q", "ngram_hint", "qk_norm_rope_gate", "qsa_tail_store", "qsa_work"}


def fixture(name):
    return (FIXTURES / name).read_text()


def cells(result, check, status=None):
    return [c for c in result["cells"] if c["check"] == check and (status is None or c["status"] == status)]


def find(result, check, op, size, key="M"):
    return next(c for c in cells(result, check) if c["point"] == {"op": op, key: size})


def kbench_text(op, values, key="M", refused=()):
    lines = [f"{op} {key}={value} device kernel rel_l2=0 max_abs=0 max_rel=0 tol=0 ok" for value in values]
    lines += [f"{op} {key}={value} oracle refused: shape this kernel does not serve" for value in refused]
    lines += [f"{len(values)} checked, {len(values)} passed, 0 failed, {len(refused)} skipped, 0 diverged, 0 capped",
              f"memory: {len(values)} case(s) ran inside guarded allocations, 0 wrote outside one",
              "fusions: 1 byte-identical to their declared chain, 0 differ"]
    return "\n".join(lines) + "\n"


class KernelParserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.real = kc.parse(fixture("mini-2.1.0-card.txt"))

    def test_real_summary_and_cases(self):
        self.assertEqual(self.real.summary, kc.Summary(1380, 1380, 0, 212, 12, 4846))
        self.assertEqual((self.real.memory_guarded, self.real.memory_overruns), (697, 0))
        self.assertEqual((self.real.fusion_identical, self.real.fusion_differences), (28, 0))
        self.assertEqual(Counter(c.verdict for c in self.real.cases), {"ok": 1380, "refused": 10})
        self.assertEqual((len(self.real.skipped), len(self.real.divergences)), (7, 12))
        self.assertTrue(any(c.point_key == "q_len" for c in self.real.cases))
        self.assertTrue(any("weights synthesised" in c.note for c in self.real.cases))

    def test_malformed_line_is_not_dropped(self):
        with self.assertRaisesRegex(ValueError, "line 2:.*malformed case"):
            kc.parse(fixture("malformed.txt"))
        with self.assertRaisesRegex(ValueError, "line 2:"):
            kc.parse("I loader: ready\n  unexpected garbage\n")

    def test_invalid_point_and_error_number(self):
        text = fixture("clean.txt")
        for old, new in [("M=1 ", "M=0 "), ("M=1 ", "M=oops "),
                         ("rel_l2=0.000e+00", "rel_l2=oops"), (" ok", " MAYBE")]:
            with self.subTest(new=new), self.assertRaisesRegex(ValueError, "line 2:"):
                kc.parse(text.replace(old, new, 1))

    def test_geometry_after_point_and_vector_geometry(self):
        case = next(c for c in self.real.cases if c.kernel == "gemm_bf16_nt_m16")
        self.assertEqual((case.op, case.point_key, case.point_value), ("gemm_nt", "M", 1))
        self.assertTrue(any(c.op == "rope" for c in self.real.cases))

    def test_fail_control_names_op_kernel_and_error(self):
        result = kc.judge([kc.parse(fixture("fail.txt"))], [1, 4])
        bad = find(result, "failures", "embed_lookup", 1)
        self.assertEqual(bad["status"], "fail")
        self.assertIn("embed_lookup_bf16", bad["reason"])
        self.assertIn("rel_l2 exceeds tolerance", bad["reason"])
        self.assertIn("rel_l2=", bad["reason"])
        self.assertEqual(result["verdict"], "fail")

    def test_memory_and_fusion_controls(self):
        for name, check in [("memory.txt", "memory"), ("fusion.txt", "fusions")]:
            with self.subTest(check=check):
                result = kc.judge([kc.parse(fixture(name))], [1, 4])
                self.assertEqual(cells(result, check)[0]["status"], "fail")
                self.assertEqual(cells(result, check)[0]["value"], 1)
                self.assertEqual(result["verdict"], "fail")

    def test_host_only_point_fails(self):
        result = kc.judge([kc.parse(fixture("host-only.txt"))], [1, 4])
        bad = find(result, "device_fallback", "embed_lookup", 4)
        self.assertEqual(bad["status"], "fail")
        self.assertEqual(bad["reason"], "no device kernel for op embed_lookup at M=4: "
                         "it would run on the CPU or the reference")

    def test_real_unverified_ops_and_counts(self):
        result = kc.judge([self.real], [1, 3, 4])
        gaps = cells(result, "unverified")
        self.assertEqual({c["point"]["op"] for c in gaps}, UNVERIFIED)
        self.assertTrue(all(c["status"] == "untested" and c["reason"] and c["value"] > 0 for c in gaps))
        by_op = {c["point"]["op"]: c["value"] for c in gaps}
        self.assertEqual(by_op["gated_had_quant_i8g"], 90)
        self.assertEqual(by_op["qsa_tail_store"], 9)
        self.assertEqual(by_op["qsa_work"], 3)

    def test_coverage_union_adds_missing_odd_size(self):
        result = kc.judge([self.real], [1, 3, 4])
        self.assertEqual(find(result, "coverage", "embed_lookup", 3)["status"], "untested")
        self.assertIn("never ran op embed_lookup at M=3", find(result, "coverage", "embed_lookup", 3)["reason"])
        for size in [1, 4]:
            self.assertEqual(find(result, "coverage", "embed_lookup", size)["status"], "pass")
        maxtok = kc.parse(fixture("mini-2.1.0-card-maxtok3.txt"))
        self.assertEqual(maxtok.summary, kc.Summary(429, 429, 0, 75, 6, 1361))
        union = kc.judge([self.real, maxtok], [1, 3, 4])
        self.assertEqual(find(union, "coverage", "embed_lookup", 3)["status"], "pass")
        self.assertEqual(find(result, "coverage", "gdn_conv_update", 3, "q_len")["status"], "untested")
        self.assertEqual(find(union, "coverage", "gdn_conv_update", 3, "q_len")["status"], "pass")

    def test_real_all_refusal_size_is_not_served(self):
        result = kc.judge([self.real], [32])
        self.assertFalse(any(c["point"] == {"op": "gdn_recurrent_update", "q_len": 32}
                             for c in result["cells"]))
        refused = next(n for n in result["not_served"] if n["op"] == "gdn_recurrent_update")
        self.assertEqual((refused["key"], refused["value"], refused["why"]), ("q_len", 32, "reference refused"))

    def test_band_cap_at_matching_maxtok_has_evidence_and_no_cell(self):
        run = kc.parse(kbench_text("rope_table", [1, 64]))
        run.max_tok = 128
        result = kc.judge([run], [1, 64, 128], spec_depth=3)
        self.assertFalse(any(c["point"] == {"op": "rope_table", "M": 128} for c in result["cells"]))
        self.assertEqual(result["not_served"], [{"op": "rope_table", "key": "M", "value": 128, "why": "band",
                                                 "evidence": {"largest": 64, "max_tok": 128}}])

    def test_missing_case_without_matching_maxtok_stays_untested(self):
        run = kc.parse(kbench_text("rope_table", [1, 64]))
        for max_tok in (None, 65):
            with self.subTest(max_tok=max_tok):
                run.max_tok = max_tok
                result = kc.judge([run], [128], spec_depth=3)
                self.assertEqual(find(result, "coverage", "rope_table", 128)["status"], "untested")
                self.assertEqual(result["not_served"], [])

    def test_a_kernel_refusing_its_selected_geometry_is_a_failed_device_case_not_a_serving_limit(self):
        # rad-kbench 2.1.0 at --kv-cache-dtype i8 (the served cache width): every int8-cache attention case is refused
        # by the kernel it selected, because rad-kbench describes the cache differently from the engine.
        line = ("  attn_paged             head_dim=256 gqa=6 causal=1 window=0 n_head=12 block_size=16 max_seqs=32 "
                "max_ctx=262144 q_dtype=bf16 kv_dtype=i8 q_len=9 splits=0 FAIL  libr4d/attn_decode_h256_gqa6_i8 "
                "refused the geometry it was selected for: non-contiguous operand where contiguity is required")
        case = kc.parse_case(line.strip())
        self.assertEqual((case.op, case.point_key, case.point_value, case.domain, case.kernel),
                         ("attn_paged", "q_len", 9, "device", "attn_decode_h256_gqa6_i8"))
        self.assertTrue(case.verdict.startswith("FAIL"))
        text = kbench_text("attn_paged", [1, 9], "q_len").replace("attn_paged q_len=9 device kernel rel_l2=0 "
                                                                  "max_abs=0 max_rel=0 tol=0 ok", line.strip())
        result = kc.judge([kc.parse(text)], [1, 9])
        self.assertEqual(find(result, "coverage", "attn_paged", 9, "q_len")["status"], "fail")
        self.assertEqual(find(result, "failures", "attn_paged", 9, "q_len")["status"], "fail")
        self.assertEqual(result["not_served"], [])

    def test_an_op_with_no_batch_size_is_one_point_judged_for_correctness_only(self):
        # The prefetch oracle's cases (radiance fix ed665cd0) carry bytes and nb, no M or q_len.
        line = ("prefetch               bytes=12582912 nb=64                         device   prefetch         "
                "rel_l2=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=0.0e+00 ok")
        case = kc.parse_case(line)
        self.assertEqual((case.op, case.point_key, case.point_value, case.verdict), ("prefetch", "case", 0, "ok"))
        result = kc.judge([kc.parse(kbench_text("add", [1, 2]).replace("add M=1 ", line + "\nadd M=1 ", 1))], [1, 2])
        prefetch = [c for c in result["cells"] if c["point"].get("op") == "prefetch"]
        self.assertEqual([(c["check"], c["status"]) for c in prefetch], [("device_fallback", "pass")])

    def test_all_refusals_are_not_served_but_a_passing_device_case_covers(self):
        run = kc.parse(kbench_text("gdn_recurrent_update", [1, 16], "q_len", [17, 17]))
        result = kc.judge([run], [1, 16, 17])
        self.assertFalse(any(c["point"] == {"op": "gdn_recurrent_update", "q_len": 17} for c in result["cells"]))
        self.assertEqual(result["verdict"], "incomplete")
        self.assertEqual(result["not_served"], [{"op": "gdn_recurrent_update", "key": "q_len", "value": 17,
                                                 "why": "reference refused", "evidence": {
                                                     "refusals": ["shape this kernel does not serve"]}}])
        passing = kc.parse(kbench_text("gdn_recurrent_update", [17], "q_len"))
        result = kc.judge([run, passing], [17])
        self.assertEqual(find(result, "coverage", "gdn_recurrent_update", 17, "q_len")["status"], "pass")
        self.assertEqual(result["not_served"], [])

    def test_sequence_bound_stays_untested_with_max_seqs_reason(self):
        for max_seqs in (8, 12):
            with self.subTest(max_seqs=max_seqs):
                bound = max_seqs * 4
                run = kc.parse(kbench_text("logits_gemm", [1, bound]))
                run.max_tok = 128
                result = kc.judge([run], [128], spec_depth=3, max_seqs=max_seqs)
                missing = find(result, "coverage", "logits_gemm", 128)
                self.assertEqual(missing["status"], "untested")
                self.assertEqual(missing["reason"], f"rad-kbench declares at {max_seqs} sequences, so this op's "
                                 f"rows stop at {bound} = {max_seqs} x (3 + 1); rerun with --max-seqs")
                self.assertEqual(result["not_served"], [])

    def test_real_device_fallback_findings(self):
        # hc_read: libr4d has rows for it, but none serves this container's geometry, so it ran on the host only.
        # qsa_*: the device kernel ran and was "described differently" from libref: untested, not a fallback.
        result = kc.judge([self.real], [1, 3, 4])
        bad = cells(result, "device_fallback", "fail")
        self.assertEqual(Counter(c["point"]["op"] for c in bad), {"hc_read": 10})
        unsure = cells(result, "device_fallback", "untested")
        self.assertEqual(Counter(c["point"]["op"] for c in unsure), {"qsa_tail_store": 9, "qsa_work": 3})

    def test_union_keeps_failures(self):
        runs = [kc.parse(fixture(name)) for name in ["clean.txt", "fail.txt"]]
        result = kc.judge(runs, [1, 4])
        self.assertEqual(result["verdict"], "fail")
        self.assertEqual(len(cells(result, "failures", "fail")), 1)

    def test_row_invariance_is_left_to_the_engine_layer(self):
        # judged end to end by the engine invariance check at every contract batch size, not as a kernel cell
        result = kc.judge([kc.parse(fixture("clean.txt"))], [1, 4])
        self.assertEqual(cells(result, "row_invariance"), [])

    def test_missing_or_zero_measurements_are_untested(self):
        text = fixture("clean.txt")
        run = kc.parse(text.replace("memory: 3 case(s) ran inside guarded allocations, 0 wrote outside one", ""))
        result = kc.judge([run], [1, 4])
        self.assertEqual(cells(result, "memory")[0]["status"], "untested")
        run = kc.parse(text.replace("fusions: 1", "fusions: 0"))
        self.assertEqual(cells(kc.judge([run], [1]), "fusions")[0]["status"], "untested")
        host = kc.parse("\n".join(s for s in text.splitlines() if " device " not in s))
        self.assertEqual(cells(kc.judge([host], [1]), "device_fallback")[0]["status"], "untested")

    def test_verdict_and_exit_mapping(self):
        for status, verdict, code in [("pass", "pass", 0), ("fail", "fail", 1),
                                      ("skip", "incomplete", 3), ("untested", "incomplete", 3)]:
            result = {"verdict": kc.verdict([{"status": status}])}
            self.assertEqual(result["verdict"], verdict)
            self.assertEqual(kc.exit_code(result), code)


class KernelCLITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=FIXTURES)
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.contract = self.directory / "contract.yaml"
        self.contract.write_text("contract: 1\nname: test\nengine: {unrelated: ignored}\n"
                                 "kernel:\n  m_points: [1, 3, 4, 5]\n  spec_concurrency: [2]\n"
                                 "  min_efficiency: 0.6\n  bench_flush_mib: 1024\n")

    def cli(self, *arguments):
        return subprocess.run([sys.executable, str(SCRIPT), *map(str, arguments)],
                              capture_output=True, text=True, timeout=15)

    def fake(self, name="clean.txt", mode="normal"):
        path = self.directory / "fake_kbench.py"
        path.write_text(
            "import json, sys, time\nfrom pathlib import Path\n"
            f"root = Path({str(FIXTURES)!r})\n"
            f"with Path({str(self.directory / 'argv.jsonl')!r}).open('a') as log:\n"
            "    log.write(json.dumps(sys.argv[1:]) + '\\n')\n"
            f"mode = {mode!r}\n"
            "if mode == 'timeout': time.sleep(20)\n"
            "if mode == 'crash':\n    print('I fake crashed'); sys.exit(1)\n"
            f"text = (root / {name!r}).read_text()\n"
            "if '--max-tok' in sys.argv and mode == 'normal':\n"
            "    size = sys.argv[sys.argv.index('--max-tok') + 1]\n"
            "    text = (root / 'maxtok-3.txt').read_text().replace('M=3 ', 'M=' + size + ' ')\n"
            "if '--report' in sys.argv:\n"
            "    Path(sys.argv[sys.argv.index('--report') + 1]).write_text((root / 'bench-2.1.0-27b-seqs32-flush256.md').read_text())\n"
            "print(text, end='')\nprint('D fake diagnostic', file=sys.stderr)\n"
            "sys.exit(1 if mode == 'failed' else 0)\n")
        return [sys.executable, str(path), "--opaque", "some value"]

    def test_runner_missing_sizes_and_opaque_prefix(self):
        prefix = self.fake()
        out = self.directory / "out"
        completed = self.cli("run", "--contract", self.contract, "--out", out, "--", *prefix)
        self.assertEqual(completed.returncode, 3, completed.stderr)   # no measured machine ceilings
        result = json.loads((out / "result.json").read_text())
        self.assertEqual((result["layer"], result["contract"], result["verdict"]), ("kernel", "test", "incomplete"))
        self.assertEqual(result["contract_sha256"], hashlib.sha256(self.contract.read_bytes()).hexdigest())
        self.assertEqual(len(result["runs"]), 3)
        self.assertEqual(result["runs"][0]["argv"], prefix + ["-v", "--max-cases", "1", "--bench", "--bench-flush", "1024",
                                                                         "--report", str(out / "base.md")])
        for size, record in zip([3, 5], result["runs"][1:]):
            self.assertEqual(record["argv"], prefix + ["-v", "--max-cases", "1", "--max-tok", str(size),
                                                        "--bench", "--bench-flush", "1024", "--report",
                                                        str(out / f"maxtok-{size}.md")])
            self.assertEqual(record["exit"], 0)
            self.assertEqual(find(result, "coverage", "embed_lookup", size)["status"], "pass")
            self.assertTrue(Path(record["file"]).exists())
        received = [json.loads(s) for s in (self.directory / "argv.jsonl").read_text().splitlines()]
        self.assertEqual(received, [r["argv"][2:] for r in result["runs"]])
        self.assertEqual(len(completed.stderr.splitlines()), 4)
        self.assertIn("0 not served", completed.stderr)
        self.assertTrue((out / "base.md").exists())
        self.assertTrue((out / "maxtok-3.md").exists())
        self.assertTrue((out / "maxtok-5.md").exists())
        self.assertIn("speed:", completed.stderr)
        self.assertIn("D fake diagnostic", (out / "base.txt").read_text())

    def test_runner_failure_with_summary_and_crash_without(self):
        for name, mode, expected in [("fail.txt", "failed", 1), ("clean.txt", "crash", 2)]:
            with self.subTest(mode=mode):
                prefix = self.fake(name, mode)
                out = self.directory / mode
                completed = self.cli("run", "--contract", self.contract, "--out", out, "--", *prefix)
                self.assertEqual(completed.returncode, expected, completed.stderr)
                if expected == 1:
                    result = json.loads((out / "result.json").read_text())
                    self.assertEqual(result["verdict"], "fail")
                else:
                    self.assertIn("crashed (exit 1)", completed.stderr)

    def test_runner_timeout_is_usage_error(self):
        prefix = self.fake(mode="timeout")
        completed = self.cli("run", "--contract", self.contract, "--out", self.directory / "out",
                             "--timeout", "0.1", "--", *prefix)
        self.assertEqual(completed.returncode, 2)
        self.assertIn("timed out", completed.stderr)

    def test_judge_saved_outputs(self):
        completed = self.cli("judge", "--contract", self.contract,
                             FIXTURES / "clean.txt", FIXTURES / "maxtok-3.txt")
        self.assertEqual(completed.returncode, 3, completed.stderr)
        result = json.loads(completed.stdout)
        self.assertEqual(find(result, "coverage", "embed_lookup", 3)["status"], "pass")
        self.assertEqual(find(result, "coverage", "embed_lookup", 5)["status"], "untested")
        self.assertEqual(len(result["runs"]), 2)
        self.assertTrue(all("no --bench report" in c["reason"] for c in cells(result, "speed")))

    def test_judge_gets_band_evidence_only_from_maxtok_filename(self):
        text = kbench_text("rope_table", [1, 2])
        for name, status in (("other-5.txt", "untested"), ("maxtok-5.txt", "not served")):
            with self.subTest(name=name):
                path = self.directory / name
                path.write_text(text)
                completed = self.cli("judge", "--contract", self.contract, path)
                result = json.loads(completed.stdout)
                if status == "untested":
                    self.assertEqual(find(result, "coverage", "rope_table", 5)["status"], status)
                    self.assertEqual(result["not_served"], [])
                else:
                    self.assertEqual(result["not_served"][0]["value"], 5)
                    self.assertIn("1 not served", completed.stderr)

    def test_judge_sequence_bound_uses_default_or_explicit_max_seqs(self):
        self.contract.write_text("contract: 1\nname: test\nkernel:\n  m_points: [1, 128]\n  spec_concurrency: []\n"
                                 "  min_efficiency: 0.6\n  bench_flush_mib: 1024\n")
        for max_seqs, flags in ((8, []), (12, ["--max-seqs", "12"])):
            with self.subTest(max_seqs=max_seqs):
                path = self.directory / "maxtok-128.txt"
                path.write_text(kbench_text("cast", [1, max_seqs * 4]))
                completed = self.cli("judge", "--contract", self.contract, "--spec-depth", "3", *flags, path)
                self.assertEqual(completed.returncode, 3, completed.stderr)
                result = json.loads(completed.stdout)
                self.assertEqual(result["kbench"], {"max_seqs": max_seqs, "tp": 1})
                missing = find(result, "coverage", "cast", 128)
                self.assertIn(f"declares at {max_seqs} sequences", missing["reason"])
                self.assertIn("rerun with --max-seqs", missing["reason"])
                self.assertEqual(result["not_served"], [])

    def test_run_argv_forwards_declaration_flags_only_when_requested_and_records_them(self):
        for label, flags, expected, forwarded in (
                ("default", [], {"max_seqs": 8, "tp": 1}, []),
                ("explicit", ["--max-seqs", "12", "--tp", "2"], {"max_seqs": 12, "tp": 2},
                 ["--max-seqs", "12", "--tp", "2"]),
                ("stock", ["--max-seqs", "8", "--tp", "1"], {"max_seqs": 8, "tp": 1}, ["--max-seqs", "8"])):
            with self.subTest(label=label):
                prefix = self.fake()
                out = self.directory / label
                completed = self.cli("run", "--contract", self.contract, "--out", out, *flags, "--", *prefix)
                self.assertEqual(completed.returncode, 3, completed.stderr)
                result = json.loads((out / "result.json").read_text())
                self.assertEqual(result["kbench"], expected)
                for record in result["runs"]:
                    argv = record["argv"]
                    self.assertEqual(argv[len(prefix):argv.index("-v")], forwarded)

    def test_run_does_not_rerun_not_served_sizes_and_sets_max_tok(self):
        args = SimpleNamespace(prefix=["--", "rad-kbench"], timeout=1, out=self.directory / "out",
                               spec_depth=0, max_seqs=None, tp=1)
        base = kc.parse(kbench_text("rope_table", [1, 2], refused=[5]))
        capped = kc.parse(kbench_text("rope_table", [1, 2]))
        with patch.object(kc, "execute", side_effect=[base, capped]) as execute:
            runs = kc.run_command(args, [1, 3, 5], [])
        self.assertEqual(execute.call_count, 2)
        self.assertEqual([c.args[1].name for c in execute.call_args_list], ["base.txt", "maxtok-3.txt"])
        self.assertEqual([r.max_tok for r in runs], [None, 3])
        self.assertEqual([(n["value"], n["why"]) for n in kc.judge(runs, [3, 5])["not_served"]],
                         [(3, "band"), (5, "reference refused")])

    def test_run_skips_sizes_newly_refused_by_an_earlier_rerun(self):
        args = SimpleNamespace(prefix=["rad-kbench"], timeout=1, out=self.directory / "out",
                               spec_depth=0, max_seqs=None, tp=1)
        base = kc.parse(kbench_text("op", [1, 2]))
        rerun = kc.parse(kbench_text("op", [1, 3], refused=[5]))
        with patch.object(kc, "execute", side_effect=[base, rerun]) as execute:
            runs = kc.run_command(args, [3, 5], [])
        self.assertEqual(execute.call_count, 2)
        self.assertEqual(kc.judge(runs, [5])["not_served"][0]["why"], "reference refused")

    def test_declaration_flags_require_positive_integers(self):
        for command, flag in (("run", "--max-seqs"), ("run", "--tp"), ("judge", "--max-seqs")):
            for value in ("0", "-1", "1.5"):
                with self.subTest(command=command, flag=flag, value=value):
                    tail = ["--out", self.directory / "out", "--", "rad-kbench"] if command == "run" else [
                        FIXTURES / "clean.txt"]
                    completed = self.cli(command, "--contract", self.contract, flag, value, *tail)
                    self.assertEqual(completed.returncode, 2)
                    self.assertIn(flag, completed.stderr)
                    if value != "1.5":
                        self.assertIn("must be a positive integer", completed.stderr)

    def test_contract_validation_and_spec_points(self):
        contract = kc.load_contract(self.contract)
        self.assertEqual(kc.contract_sizes(contract, 0), [1, 3, 4, 5])
        self.assertEqual(kc.contract_sizes(contract, 2), [1, 3, 4, 5, 6])
        base = self.contract.read_text()
        for old, new, error in [("contract: 1", "contract: true", "contract must be 1"),
                                ("contract: 1", "contract: 2", "contract must be 1"),
                                ("m_points", "m_pionts", "m_pionts"),
                                ("[1, 3, 4, 5]", "[true]", "positive integers"),
                                ("[1, 3, 4, 5]", "[0]", "positive integers"),
                                ("min_efficiency: 0.6", "min_efficiency: 0", "min_efficiency"),
                                ("min_efficiency: 0.6", "min_efficiency: 1.1", "min_efficiency"),
                                ("min_efficiency: 0.6", "min_efficiency: true", "min_efficiency"),
                                ("min_efficiency: 0.6", "min_efficiency: .nan", "min_efficiency"),
                                ("bench_flush_mib: 1024", "bench_flush_mib: 0", "bench_flush_mib"),
                                ("bench_flush_mib: 1024", "bench_flush_mib: 1.5", "bench_flush_mib"),
                                ("bench_flush_mib: 1024", "bench_flush_mib: true", "bench_flush_mib")]:
            self.contract.write_text(base.replace(old, new))
            with self.subTest(new=new), self.assertRaisesRegex(ValueError, error):
                kc.load_contract(self.contract)
        with self.assertRaisesRegex(ValueError, "contract soak has no kernel section"):
            kc.load_contract(ROOT.parent / "contract/contracts/soak.yaml")

    def test_usage_errors(self):
        completed = self.cli("run", "--contract", self.contract, "--out", self.directory / "out", "--")
        self.assertEqual(completed.returncode, 2)
        self.assertIn("command prefix", completed.stderr)
        completed = self.cli("judge", "--contract", self.contract, "--spec-depth", "-1", FIXTURES / "clean.txt")
        self.assertEqual(completed.returncode, 2)


class KernelDockerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.model = self.directory / "model.rad"
        self.model.write_bytes(b"model")
        self.machine = {"results": str(self.directory / "results"), "kernel_card": "0000:aa:00.0"}

    def arguments(self, *extra):
        return ["kernels", "--release", "2.1.0", "--model", str(self.model), "--label", "test",
                "--contract", "fast", "--env", "ROCR_VISIBLE_DEVICES=1", *map(str, extra)]

    def test_overlay_mounts_every_file_read_only_and_records_hashes_with_declaration_flags(self):
        overlay = self.directory / "overlay"
        files = {"opt/radiance/bin/rad-kbench": b"patched kbench", "opt/radiance/lib/libref.so": b"patched ref"}
        for name, data in files.items():
            path = overlay / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        (overlay / "ignored.txt").write_text("outside the installation")
        with patch.object(gpulab, "load_machine", return_value=self.machine), \
                patch.object(gpulab, "gpu_session", return_value=contextlib.nullcontext()), \
                patch.object(gpulab, "run", return_value=0) as run, \
                patch.object(gpulab.subprocess, "run"), contextlib.redirect_stdout(io.StringIO()):
            rc = gpulab.main(self.arguments("--overlay", overlay, "--max-seqs", "12", "--tp", "2",
                                            "--kv-cache-dtype", "i8"))
        self.assertEqual(rc, 0)
        argv = run.call_args.args[0]
        self.assertEqual(argv[argv.index("--kv-cache-dtype") + 1], "i8")   # rad-kbench's own flag, after docker
        self.assertGreater(argv.index("--kv-cache-dtype"), argv.index("docker"))
        for name in files:
            mount = f"{overlay.resolve() / name}:/{name}:ro"
            self.assertIn(mount, argv)
            self.assertEqual(argv[argv.index(mount) - 1], "-v")
        self.assertFalse(any("ignored.txt" in word for word in argv))
        self.assertEqual(argv[argv.index("--max-seqs") + 1], "12")
        self.assertEqual(argv[argv.index("--tp") + 1], "2")
        self.assertLess(argv.index("--max-seqs"), argv.index("docker"))
        self.assertEqual(argv[argv.index("--machine") + 1], str(gpulab.machine_file(None)))
        self.assertEqual(argv[argv.index("--card") + 1], "0000:aa:00.0")
        manifests = list((self.directory / "results").glob("*/kernels-test/overlay.json"))
        self.assertEqual(len(manifests), 1)
        self.assertEqual(json.loads(manifests[0].read_text()), {
            "path": str(overlay.resolve()), "files": [{"file": "/" + name, "sha256": hashlib.sha256(data).hexdigest()}
                                           for name, data in sorted(files.items())]})

    def test_unknown_card_passes_no_calibration_arguments(self):
        self.machine.pop("kernel_card")
        with patch.object(gpulab, "load_machine", return_value=self.machine), \
                patch.object(gpulab, "gpu_session", return_value=contextlib.nullcontext()), \
                patch.object(gpulab, "run", return_value=0) as run, \
                patch.object(gpulab.subprocess, "run"), contextlib.redirect_stdout(io.StringIO()):
            rc = gpulab.main(self.arguments())
        self.assertEqual(rc, 0)
        self.assertNotIn("--machine", run.call_args.args[0])
        self.assertNotIn("--card", run.call_args.args[0])

    def test_missing_or_empty_overlay_is_refused_by_name_before_any_lock(self):
        missing = self.directory / "missing"
        empty = self.directory / "empty"
        (empty / "opt/radiance/bin").mkdir(parents=True)
        for overlay, message in ((missing, "no opt/radiance"), (empty, "no files")):
            with self.subTest(overlay=overlay), \
                    patch.object(gpulab, "load_machine", return_value=self.machine), \
                    patch.object(gpulab, "gpu_session") as session, patch.object(gpulab, "run") as run, \
                    contextlib.redirect_stderr(io.StringIO()) as stderr:
                rc = gpulab.main(self.arguments("--overlay", overlay))
                self.assertEqual(rc, 2)
                self.assertIn(str(overlay), stderr.getvalue())
                self.assertIn(message, stderr.getvalue())
                session.assert_not_called()
                run.assert_not_called()
                self.assertFalse((self.directory / "results").exists())


if __name__ == "__main__":
    unittest.main()


class FailedCaseDetailTests(unittest.TestCase):
    # rad-kbench 2.1.0 with --max-seqs 32, 2026-11-19: a failing sample_typical at 128 rows and its detail lines
    TEXT = """rad-kbench /models/m.rad
  sample_typical         n_cand=1024 M=64                             device   sample_typical_f32 rel_l2=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=1.0e-06 ok  [weights synthesised: not in the container]
      per operand: cand_idx=0.000e+00 cand_val=0.000e+00
  sample_typical         n_cand=1024 M=128                            device   sample_typical_f32 rel_l2=2.658e-03 max_abs=4.880e+02 max_rel=1.002e+00 tol=1.0e-06 FAIL  [weights synthesised: not in the container]
      per operand: cand_idx=2.658e-03(1 id(s) wrong) cand_val=0.000e+00(1 non-finite)
      1 element(s) are finite on one side and not the other (a failure at any tolerance)
      3 id(s) differ from the reference's (2 more are ties)
2 checked, 1 passed, 1 failed, 0 skipped, 0 diverged, 0 capped
"""

    def test_a_failed_cases_detail_lines_parse_and_the_case_still_fails(self):
        run = kc.parse(self.TEXT)
        self.assertEqual([(c.point_value, c.verdict.split()[0]) for c in run.cases], [(64, "ok"), (128, "FAIL")])
        result = kc.judge([run], [64, 128])
        self.assertEqual(result["verdict"], "fail")
        self.assertEqual(find(result, "failures", "sample_typical", 128)["status"], "fail")

    def test_an_unknown_indented_line_is_still_refused(self):
        with self.assertRaises(ValueError):
            kc.parse(self.TEXT.replace("      1 element(s) are finite", "      1 element(s) are fine"))
