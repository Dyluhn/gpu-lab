"""Hand-calculated speed-floor controls; no GPU or machine-specific paths."""
from dataclasses import replace
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

try:
    from radiance import kernel_contract as kc
except ModuleNotFoundError:
    import kernel_contract as kc
from radiance import op_floors as floors
from contract.engine import spec
import yaml
from sol.ceilings import CeilingError, Ceilings, Measured, card_ceilings


FIXTURES = Path(__file__).resolve().parent / "fixtures/kbench"
REPORT = FIXTURES / "bench-2.1.0-27b-seqs32-flush256.md"
CARD = "0000:aa:00.0"
CEILINGS = Ceilings({
    "stream_gbps": Measured(629.272129, "2026-01-01", "stream", "test"),
    "matrix_tflops.iu8": Measured(327.181948, "2026-01-02", "matrix", "test"),
    "matrix_tflops.bf16": Measured(160, "2026-01-03", "matrix", "test"),
})


class OpFloorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = REPORT.read_text()
        cls.speed = floors.parse(cls.report)

    def row(self, op, size, operands=None, host=False):
        return next(r for r in self.speed.rows if r.op == op and r.point_value == size and r.host == host
                    and (operands is None or r.operands == operands))

    def cell(self, row, ceilings=CEILINGS, bar=0.6):
        return kc.speed_cells([kc.Run(speed=floors.Speed(2.19, [row]))], [row.point_value], bar, ceilings, card=CARD)[0]

    def test_real_bench_stdout_accepts_timing_metadata_only_inside_its_block(self):
        text = REPORT.with_suffix(".txt").read_text()
        run = kc.parse(text)
        self.assertEqual(run.summary, kc.Summary(326, 326, 0, 6, 0, 10696))
        self.assertEqual(len(run.cases), 6)
        self.assertEqual(kc.parse(text.replace("timing: 326 case(s) timed, 167 of the 167 on the device behind a gate",
                                              "timing: 0 case(s) timed, 1 not (the report's speed notes say why)")).summary,
                         kc.Summary(326, 326, 0, 6, 0, 10696))
        with self.assertRaisesRegex(ValueError, "line 23: unknown or malformed case"):
            kc.parse(text.replace("  device:", "  unexpected:"))
        with self.assertRaisesRegex(ValueError, "unknown or malformed case"):
            kc.parse(text + "device: stray metadata outside timing block\n")

    def test_wrong_slowest_card_ceiling_fails_floor_above(self):
        # Using the TP/slowest-card stream for another card is wrong:
        # 171.40 * 1048576 / 629272.129 = 285.609227 us;
        # 2*1*34816*5120 / 327181948 = 1.089656 us; 285.609227 / 266.58 = 1.071383.
        row = self.row("gemm_nt_q", 1, "171.40 MiB")
        cell = self.cell(row)
        self.assertEqual(cell["status"], "fail")
        self.assertEqual(cell["reason"], kc.FLOOR_ABOVE)
        self.assertAlmostEqual(cell["value"], 1.0714, places=4)
        self.assertAlmostEqual(cell["evidence"]["floor_us"], 285.61, places=2)
        self.assertEqual(cell["evidence"]["bound"], "bytes")
        self.assertEqual(cell["evidence"]["bytes_from"], "operands")
        self.assertEqual(cell["evidence"]["ceilings"]["stream_gbps"],
                         {"value": 629.272129, "measured_at": "2026-01-01"})
        self.assertEqual(cell["point"], {"op": "gemm_nt_q", "M": 1, "kernel": "gemm_iq8r_nt_m16",
                                         "operands": "171.40 MiB"})

    def test_benchmark_card_ceiling_and_actual_zero_interval(self):
        # 171.40 MiB = 179725926.4 B (the displayed allocation is rounded).
        # / 673740.669 B/us = 266.758316 us; / 266.58 = 1.000668903.
        # The fixture reports ±0.0%; 1.000668903 is inside the 1% ceiling tolerance, so the kernel is at its card's
        # ceiling and passes.
        ceilings = Ceilings(dict(CEILINGS.values, stream_gbps=Measured(673.740669, "2026-01-04", "stream", "test")))
        row = self.row("gemm_nt_q", 1, "171.40 MiB")
        cell = self.cell(row, ceilings=ceilings)
        self.assertEqual(row.ci_pct, 0.0)
        self.assertEqual((cell["status"], cell["reason"]), ("pass", ""))
        self.assertAlmostEqual(cell["evidence"]["floor_us"], 266.758316, places=6)
        self.assertAlmostEqual(cell["value"], 1.000668903)
        self.assertEqual(cell["evidence"]["card"], CARD)
        self.assertEqual(cell["evidence"]["ceilings"]["stream_gbps"],
                         {"value": 673.740669, "measured_at": "2026-01-04"})
        # 266.758316 / 261.5 = 1.020108, beyond the 1% tolerance: the floor is wrong somewhere.
        cell = self.cell(replace(row, device_us=261.5), ceilings=ceilings)
        self.assertEqual((cell["status"], cell["reason"]), ("fail", kc.FLOOR_ABOVE))

    def test_clearly_above_floor_synthetic_time_fails(self):
        # Embedding is launch-bound at 2.19 us; /1 us = 2.19 > 1.01.
        cell = self.cell(replace(self.row("embed_lookup", 1), device_us=1, ci_pct=1))
        self.assertEqual((cell["status"], cell["reason"]), ("fail", kc.FLOOR_ABOVE))
        self.assertEqual(cell["value"], 2.19)

    def test_large_gemm_passes_at_bar(self):
        # 180.46 MiB = 189226024.96 bytes; memory 300.706191 us;
        # 2*128*34816*5120 = 45634027520 FLOP, compute 139.475994 us;
        # 300.706191 / 319.77 = 0.940383 >= 0.6.
        cell = self.cell(self.row("gemm_nt_q", 128, "180.46 MiB"))
        self.assertEqual(cell["status"], "pass")
        self.assertAlmostEqual(cell["value"], 0.940383, places=6)
        self.assertEqual(cell["evidence"]["flops"], 45634027520)
        self.assertEqual(cell["evidence"]["bound"], "bytes")

    def test_embedding_models_touched_rows_and_is_launch_bound(self):
        # Rows read and ids, not the written rows: 1*5120*2 + 1*4 = 10244 bytes; memory 0.016279 us;
        # launch 2.19 us wins; 2.19 / 2.67 = 0.820225.
        cell = self.cell(self.row("embed_lookup", 1))
        self.assertEqual(cell["status"], "pass")
        self.assertEqual(cell["evidence"]["bytes"], 10244)
        self.assertEqual(cell["evidence"]["bytes_from"], "model")
        self.assertEqual(cell["evidence"]["bound"], "launch")
        self.assertAlmostEqual(cell["value"], 0.820225, places=6)

    def test_restore_is_not_a_memory_time(self):
        cell = self.cell(self.row("gdn_recurrent_update", 1))
        self.assertEqual(cell["status"], "untested")
        self.assertEqual(cell["reason"], "gdn_recurrent_update: in-place operands are restored before each launch "
                         "and stay in the cache, so the time is not a memory time")

    def test_attention_memory_and_compute_sides_of_ridge(self):
        # Intensity = 6*q_len*4/(2*2) = 6 at 1, 768 at 128 FLOP/byte.
        # Ridge = 160000 / 629.272129 = 254.262016 FLOP/byte.
        # 64.03 MiB / 629272.129 = 106.695209 us; /126.33 = 0.844575.
        cell = self.cell(self.row("attn_paged", 1, "64.03 MiB"))
        self.assertEqual(cell["status"], "pass")
        self.assertAlmostEqual(cell["evidence"]["floor_us"], 106.695209, places=6)
        # At q_len 128 the bytes-only floor is a lower bound: 67.00 MiB / 629272.129 = 111.644214 us;
        # /447.99 = 0.249211, below 0.6, so it is not judged slow.
        cell = self.cell(self.row("attn_paged", 128, "67.00 MiB"))
        self.assertEqual(cell["status"], "untested")
        self.assertAlmostEqual(cell["value"], 0.249211, places=6)
        self.assertEqual(cell["reason"], "attn_paged: efficiency 0.249 is below 0.6 against a bytes-only floor "
                         "(compute-bound at q_len 128: its compute term needs the cases' context lengths), so it is "
                         "not judged slow")
        # The same lower bound passes a fast kernel: 111.644214 / 150 = 0.744295.
        cell = self.cell(replace(self.row("attn_paged", 128, "67.00 MiB"), device_us=150))
        self.assertEqual(cell["status"], "pass")

    def test_unknown_host_and_untimed_rows(self):
        row = self.row("embed_lookup", 1)
        cell = self.cell(replace(row, op="future_op"))
        self.assertEqual((cell["status"], cell["reason"]), ("untested", "future_op: no floor rule for op future_op"))
        host = self.row("embed_lookup", 1, host=True)
        self.assertEqual(kc.speed_cells([kc.Run(speed=floors.Speed(2.19, [host]))], [1], 0.6, CEILINGS, card=CARD), [])
        cell = self.cell(replace(row, device_us=None, notes="not timed: comparison failed"))
        self.assertEqual((cell["status"], cell["reason"]),
                         ("untested", "embed_lookup: not timed: comparison failed"))

    def test_missing_machine_and_required_ceiling(self):
        cell = self.cell(self.row("gemm_nt_q", 1, "171.40 MiB"), ceilings=None)
        self.assertEqual((cell["status"], cell["reason"]),
                         ("untested", "gemm_nt_q: no --machine: measured calibration is required"))
        cell = self.cell(self.row("gemm_nt_q", 1, "171.40 MiB"),
                         ceilings=Ceilings({"stream_gbps": CEILINGS.need("stream_gbps")}))
        self.assertEqual((cell["status"], cell["reason"]),
                         ("untested", "gemm_nt_q: matrix_tflops.iu8 not in calibration; run calibrate"))
        cell = self.cell(self.row("embed_lookup", 1), ceilings=Ceilings({}))
        self.assertIn("stream_gbps not in calibration", cell["reason"])

    def test_measurement_interval_and_efficiency_bar(self):
        # 285.609227/266.58 = 1.071383 is inside an 8% interval.
        row = self.row("gemm_nt_q", 1, "171.40 MiB")
        self.assertEqual(self.cell(replace(row, ci_pct=8))["status"], "pass")
        # 2.19/2.67 = 0.820225 falls below a 0.9 bar.
        cell = self.cell(self.row("embed_lookup", 1), bar=0.9)
        self.assertEqual((cell["status"], cell["reason"]), ("fail", "efficiency 0.820 is below 0.9"))

    def test_duplicate_runs_take_median_and_keep_distinct_allocations(self):
        row = self.row("embed_lookup", 1)
        runs = [kc.Run(speed=floors.Speed(2.19, [row])),
                kc.Run(speed=floors.Speed(2.19, [replace(row, device_us=4.0)])),
                kc.Run(speed=floors.Speed(2.19, [replace(row, device_us=3.0)]))]
        cells = kc.speed_cells(runs, [1], 0.6, CEILINGS, card=CARD)
        self.assertEqual(len(cells), 1)
        self.assertEqual(cells[0]["evidence"]["device_us"], 3.0)
        # Median = 3.0; efficiency = 2.19/3 = 0.73.
        self.assertAlmostEqual(cells[0]["value"], 0.73)
        runs = [kc.Run(speed=self.speed)]
        cells = kc.speed_cells(runs, [1], 0.6, CEILINGS, card=CARD)
        self.assertEqual(len([c for c in cells if c["point"]["op"] == "attn_paged"]), 3)
        self.assertEqual(kc.speed_cells(runs, [3], 0.6, CEILINGS, card=CARD), [])

    def test_gather_and_dense_compute_models(self):
        row = self.row("embed_lookup", 1)
        # 3*16*2 + 3*4 = 108 bytes (rows read and ids).
        value, evidence = floors.floor(replace(row, op="gather_rows", geometry={"M": "3", "n": "16", "dtype": "bf16"}), CEILINGS)
        self.assertEqual((value, evidence["bytes"], evidence["bytes_from"]), (2.19, 108, "model"))
        # 2*8*16*32 = 8192 FLOP for GEMM; memory and compute both below 2.19 us.
        value, evidence = floors.floor(replace(row, op="gemm_nt_bias", operands="2.00 KiB",
                                              geometry={"M": "8", "N": "16", "K": "32", "dtype": "bf16"}), CEILINGS)
        self.assertEqual((value, evidence["flops"]), (2.19, 8192))
        value, evidence = floors.floor(replace(row, op="logits_gemm", operands="2.00 KiB",
                                              geometry={"M": "8", "n_vocab": "16", "n_embd": "32", "dtype": "bf16"}), CEILINGS)
        self.assertEqual((value, evidence["flops"]), (2.19, 8192))

    def test_unmodelled_and_unknown_dtype_never_pass(self):
        row = self.row("embed_lookup", 1)
        self.assertEqual(floors.floor(replace(row, op="scatter_rows"), CEILINGS),
                         (None, "scatter_rows: gathers part of a table; no byte model"))
        # sample_topk M=128: 121.39 MiB / 629272.129 = 202.275986 us, a bytes-only lower bound;
        # /416.76 = 0.485353 is below 0.6, so untested, never failed or passed.
        topk = self.row("sample_topk", 128)
        value, evidence = floors.floor(topk, CEILINGS)
        self.assertAlmostEqual(value, 202.275986, places=6)
        self.assertEqual(evidence["partial"], "compute term not modelled")
        self.assertEqual(self.cell(topk)["status"], "untested")
        self.assertEqual(floors.floor(replace(row, geometry={"M": "1", "n_embd": "5120", "dtype": "mystery"}), CEILINGS),
                         (None, "embed_lookup: unknown dtype mystery"))
        self.assertEqual(floors.floor(replace(row, op="gemm_nt", geometry={"M": "1", "N": "1", "K": "1", "dtype": "f32"}), CEILINGS),
                         (None, "gemm_nt: no matrix ceiling for dtype f32"))

    def test_malformed_speed_reports_name_the_line(self):
        with self.assertRaisesRegex(ValueError, "line 1: missing ## Speed"):
            floors.parse("no report")
        with self.assertRaisesRegex(ValueError, "line 1811: malformed.*launch-floor"):
            floors.parse(self.report.replace("launch floor: 2.19", "launch floor: nope"))
        with self.assertRaisesRegex(ValueError, "line 1817: malformed Speed table header"):
            floors.parse(self.report.replace("device us | host us", "device ns | host us"))
        with self.assertRaisesRegex(ValueError, "line 1819: malformed Speed table"):
            floors.parse(self.report.replace("| 67.00 MiB | 12 thread(s)", "| 67.00 MiB | extra | 12 thread(s)", 1))
        with self.assertRaisesRegex(ValueError, "missing launch-floor"):
            floors.parse(self.report.replace("> launch floor:", "> floor:"))
        with self.assertRaisesRegex(ValueError, "missing or empty Speed table"):
            floors.parse("## Speed\n> launch floor: 2.19 us a launch back to back in a batch, rest\n")

    def test_judge_cli_loads_sibling_report_and_machine_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            saved = root / "base.txt"
            saved.write_text((FIXTURES / "clean.txt").read_text())
            saved.with_suffix(".md").write_text(self.report)
            machine = root / "machine.json"
            machine.write_text(json.dumps({"calibration": {"stream_gbps": {"value": 1}},
                                             "calibration_cards": {"cards": {CARD: {
                "stream_gbps": {"value": 673.740669, "measured_at": "2026-01-01", "method": "stream", "commit": "test"},
                "matrix_tflops": {"iu8": {"value": 327.181948, "measured_at": "2026-01-02", "method": "matrix", "commit": "test"},
                                   "bf16": {"value": 160, "measured_at": "2026-01-03", "method": "matrix", "commit": "test"}}}}}}))
            contract = root / "contract.yaml"
            contract.write_text("contract: 1\nname: test\nkernel:\n  m_points: [1]\n  spec_concurrency: []\n"
                                "  min_efficiency: 0.6\n  bench_flush_mib: 1024\n")
            with contextlib.redirect_stdout(io.StringIO()) as stdout, contextlib.redirect_stderr(io.StringIO()) as stderr:
                rc = kc.main(["judge", "--contract", str(contract), "--machine", str(machine), "--card", CARD, str(saved)])
            self.assertEqual(rc, 1)
            self.assertIn("speed:", stderr.getvalue())
            result = json.loads(stdout.getvalue())
            # Decode attention at the 88.01 KiB extent: launch-bound 2.19 us / 8.94 us = 0.244966, below 0.6.
            attention = next(c for c in result["cells"] if c["check"] == "speed" and c["point"]["op"] == "attn_paged"
                             and c["point"]["operands"] == "88.01 KiB")
            self.assertEqual((attention["status"], attention["reason"]), ("fail", "efficiency 0.245 is below 0.6"))
            gemm = next(c for c in result["cells"] if c["check"] == "speed" and c["point"]["op"] == "gemm_nt_q"
                        and c["point"]["operands"] == "171.40 MiB")
            self.assertEqual(gemm["status"], "pass")
            self.assertEqual(gemm["evidence"]["card"], CARD)
            self.assertEqual(gemm["evidence"]["ceilings"]["stream_gbps"]["value"], 673.740669)
            with contextlib.redirect_stdout(io.StringIO()) as stdout, contextlib.redirect_stderr(io.StringIO()):
                kc.main(["judge", "--contract", str(contract), "--machine", str(machine), str(saved)])
            result = json.loads(stdout.getvalue())
            self.assertTrue(all(c["status"] == "untested" and "no --card" in c["reason"]
                                for c in result["cells"] if c["check"] == "speed"))
            with contextlib.redirect_stdout(io.StringIO()) as stdout, contextlib.redirect_stderr(io.StringIO()):
                kc.main(["judge", "--contract", str(contract), "--machine", str(machine), "--card", "0000:bb:00.0", str(saved)])
            result = json.loads(stdout.getvalue())
            self.assertTrue(all(c["status"] == "untested" and "not found; run calibrate for this card" in c["reason"]
                                for c in result["cells"] if c["check"] == "speed"))
            data = json.loads(machine.read_text())
            del data["calibration_cards"]["cards"][CARD]["matrix_tflops"]["iu8"]
            machine.write_text(json.dumps(data))
            with contextlib.redirect_stdout(io.StringIO()) as stdout, contextlib.redirect_stderr(io.StringIO()):
                kc.main(["judge", "--contract", str(contract), "--machine", str(machine), "--card", CARD, str(saved)])
            result = json.loads(stdout.getvalue())
            self.assertTrue(all(c["status"] == "untested" and "matrix_tflops.iu8 not in calibration" in c["reason"]
                                for c in result["cells"] if c["check"] == "speed"))
            with contextlib.redirect_stdout(io.StringIO()) as stdout, contextlib.redirect_stderr(io.StringIO()):
                kc.main(["judge", "--contract", str(contract), "--card", CARD, str(saved)])
            result = json.loads(stdout.getvalue())
            self.assertTrue(all(c["status"] == "untested" and "no --machine" in c["reason"]
                                for c in result["cells"] if c["check"] == "speed"))

    def test_operands_under_the_rotation_threshold_may_be_cached_so_a_bytes_floor_only_proves_slow(self):
        # The fixture's report rotates inputs of 8.00 MiB or more (--bench-flush 256 / 32); smaller ones stay warm.
        self.assertEqual(self.speed.rows[0].cold_bytes, 8 * 1024 ** 2)
        warm = replace(self.row("embed_lookup", 1), op="add", operands="4.00 MiB", device_us=4.0,
                       geometry={"M": "128", "n": "5120", "dtype": "bf16"})
        # 4.00 MiB / 629272.129 = 6.665326 us, bytes bound; /4.0 = 1.666332: above a floor that may be too high.
        cell = self.cell(warm)
        self.assertEqual(cell["status"], "untested")
        self.assertIn("so it is not judged fast", cell["reason"])
        self.assertAlmostEqual(cell["value"], 1.666332, places=6)
        # The same floor proves a slow kernel slow: 6.665326 / 20 = 0.333266 < 0.6.
        cell = self.cell(replace(warm, device_us=20.0))
        self.assertEqual((cell["status"], cell["reason"]), ("fail", "efficiency 0.333 is below 0.6"))
        # Without a stated threshold (or with operands above it) the floor is a floor: faster than it is wrong.
        cell = self.cell(replace(warm, cold_bytes=None))
        self.assertEqual((cell["status"], cell["reason"]), ("fail", kc.FLOOR_ABOVE))
        with self.assertRaisesRegex(ValueError, "missing cold-rotation line"):
            floors.parse(self.report.replace("> cold:", "> chilly:"))

    def test_a_restore_dominated_row_with_a_negative_minimum_parses_and_stays_untested(self):
        # The 27B's sample_ngram_ban at M=32 (kernels-k27b-fixes-tp1b): restores fill the batch, so min is negative.
        text = self.report.replace(
            "| `gemm_nt_q` | `gemm_iq8r_nt_m16` | libr4d | `N=1024 K=5120 group=256 dtype=i8a8h M=1` |",
            "| `sample_ngram_ban` | `sample_ngram_ban_f32` | libr4d | `n_vocab=248320 M=32` | 0.31 | - | -0.15 | 0.87 | 20 "
            "| 52.1 | 3424 | 31.27 MiB | restore 99%; under the launch floor (2.19 us): an order of magnitude |\n"
            "| `gemm_nt_q` | `gemm_iq8r_nt_m16` | libr4d | `N=1024 K=5120 group=256 dtype=i8a8h M=1` |", 1)
        row = next(r for r in floors.parse(text).rows if r.op == "sample_ngram_ban")
        self.assertEqual(self.cell(row)["status"], "untested")

    def test_qk_norm_rope_gate_has_a_memory_floor(self):
        # Per-head norm, RoPE and gate into separate outputs (OPS.md): no compute term; 2.19 us launch-bound here.
        value, evidence = floors.floor(replace(self.row("embed_lookup", 1), op="qk_norm_rope_gate", operands="96.00 KiB",
                                               geometry={"M": "1", "head_dim": "256", "q_dtype": "bf16"}), CEILINGS)
        self.assertEqual((value, evidence["bound"], evidence["partial"]), (2.19, "launch", None))

    def test_the_least_launch_floor_of_the_runs_is_the_floor(self):
        # A cast at 3 rows took 2.19 us in a run whose own launch floor read 2.22 (1.0137 > 1.01, "above the floor");
        # another run of the same gate measured 2.19, so the floor is 2.19 and the cell passes at 1.0.
        row = replace(self.row("embed_lookup", 1), op="cast", operands="60.00 KiB", device_us=2.19, ci_pct=0.6,
                      geometry={"M": "3", "n": "5120", "from": "bf16", "to": "bf16"})
        runs = [kc.Run(speed=floors.Speed(2.22, [replace(row, launch_floor_us=2.22)])),
                kc.Run(speed=floors.Speed(2.19, []))]
        cell = kc.speed_cells(runs, [3], 0.6, CEILINGS, card=CARD)[0]
        self.assertEqual((cell["status"], cell["evidence"]["launch_floor_us"]), ("pass", 2.19))
        self.assertAlmostEqual(cell["value"], 1.0)

    def test_compute_bound_gemm_uses_matrix_floor(self):
        # 2*1024^3 = 2147483648 FLOP / 160000000 = 13.4217728 us;
        # 6 MiB / 629272.129 = 9.998 us, so compute wins; /20 us = 0.67108864.
        row = replace(self.row("embed_lookup", 1), op="gemm_nt", device_us=20, operands="6.00 MiB",
                      geometry={"M": "1024", "N": "1024", "K": "1024", "dtype": "bf16"})
        cell = self.cell(row)
        self.assertEqual((cell["status"], cell["evidence"]["bound"]), ("pass", "compute"))
        self.assertAlmostEqual(cell["value"], 0.67108864)
        self.assertAlmostEqual(cell["evidence"]["floor_us"], 13.4217728)

    def test_untimed_report_rows_parse_and_keep_their_note(self):
        text = """## Speed
> cold: each launch reads its weights, weight tables and inputs of 8.00 MiB or more from copies
> launch floor: 2.19 us a launch back to back in a batch, rest
| op | kernel | library | geometry | device us | host us | min | p90 | n | ±% | MHz | operands | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `add` | `add_device` | device_lib | `M=1 n=8 dtype=bf16` | - | - | - | - | - | - | - | - | comparison failed |
"""
        cell = self.cell(floors.parse(text).rows[0])
        self.assertEqual((cell["status"], cell["reason"]), ("untested", "add: comparison failed"))
        with self.assertRaisesRegex(ValueError, "line 6: invalid number"):
            floors.parse(text.replace("| - | - | - | - | - | - | - | - | comparison", "| nan | - | - | - | - | - | - | - | comparison"))

    def test_nonfinite_calibration_never_produces_a_floor(self):
        ceilings = Ceilings(dict(CEILINGS.values, stream_gbps=Measured(float("nan"), "2026-01-01", "stream", "test")))
        cell = self.cell(self.row("embed_lookup", 1), ceilings=ceilings)
        self.assertEqual((cell["status"], cell["reason"]),
                         ("untested", "embed_lookup: stream_gbps in calibration must be positive and finite"))

    def test_per_card_calibration_reuses_entry_validation_without_fallback(self):
        entry = {"value": 673.740669, "measured_at": "2026-01-04", "method": "stream", "commit": "test"}
        machine = {"calibration": {"stream_gbps": {"value": 629.272129}},
                   "calibration_cards": {"cards": {CARD: {"stream_gbps": entry}}}}
        self.assertEqual(card_ceilings(machine, CARD).need("stream_gbps").value, 673.740669)
        with self.assertRaisesRegex(CeilingError, "not found; run calibrate for this card"):
            card_ceilings(machine, "0000:bb:00.0")
        with self.assertRaisesRegex(CeilingError, "not found; run calibrate for this card"):
            card_ceilings({"calibration": {"stream_gbps": entry}}, CARD)
        machine["calibration_cards"]["cards"][CARD] = {"stream_gbps": {"value": 673.740669}}
        with self.assertRaisesRegex(CeilingError, "has no 'measured_at'"):
            card_ceilings(machine, CARD)
        machine["calibration_cards"]["cards"][CARD] = {"unknown": entry}
        with self.assertRaisesRegex(CeilingError, "calibration key 'unknown' is not known"):
            card_ceilings(machine, CARD)

    def test_missing_card_never_passes_even_with_explicit_ceilings(self):
        row = self.row("embed_lookup", 1)
        cells = kc.speed_cells([kc.Run(speed=floors.Speed(2.19, [row]))], [1], 0.6, CEILINGS)
        self.assertEqual((cells[0]["status"], cells[0]["reason"]),
                         ("untested", "embed_lookup: no --card: per-card calibration is required"))

    def test_engine_contract_validates_new_kernel_keys(self):
        path = Path(__file__).resolve().parent.parent / "contract/contracts/fast.yaml"
        raw = yaml.safe_load(path.read_text())
        raw["kernel"]["min_efficiency"] = 1.1
        with self.assertRaisesRegex(spec.SpecError, "kernel.min_efficiency"):
            spec.parse(raw)
        raw["kernel"]["min_efficiency"] = 0.6
        raw["kernel"]["bench_flush_mib"] = True
        with self.assertRaisesRegex(spec.SpecError, "kernel.bench_flush_mib"):
            spec.parse(raw)
