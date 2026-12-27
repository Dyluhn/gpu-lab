"""CPU tests for gpulab.py, workqueue.py, session.sh and the speed summarizer (no GPU, no Docker):
python3 -m unittest discover -s radiance -p 'test_*.py'"""
import contextlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

from gpu_lab.radiance import gpulab, workqueue

HERE = Path(__file__).resolve().parent
FIXTURES = HERE / "fixtures"

_spec = importlib.util.spec_from_file_location("summarize", HERE / "harness/tools/gates/speed/summarize.py")
summarize = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(summarize)

COMPOSE = """name: radiance-flashnext
services:
  radiance:
    extends: { file: common.yaml, service: radiance }
    command: >
      --model /models/qwen3.8-next-flash-fp8-iq4r-moe.rad
      --host :: --port ${PORT:-8000} --api-key ${RADIANCE_API_KEY:?set it}
      --tp 2 --tp-wire wht6 --max-num-seqs 8 --max-model-len 200000
      --placement expert_tiered --host-pool-mib 12288 --gpu-headroom-mib 96
      --kv-cache-dtype fp8
      --prefix-cache-mib 4096
      --num-speculative-tokens 3 --max-num-batched-tokens 2048
    volumes:
      - x:/models
"""


def machine(tmp):
    m = {"locks": [str(tmp / "a.lock"), str(tmp / "b.lock")], "stop_user_services": [], "vram_idle_mib": 4096,
         "min_mem_gib": 1, "results": str(tmp / "results"), "radiance_clone": str(tmp / "clone"),
         "kl_refs": {"ref64": str(tmp / "ref64")}}
    p = tmp / "machine.json"
    p.write_text(json.dumps(m))
    return p


def machine_with_1_7_0_tree(tmp):
    """A machine config whose 1.7.0 source tree is the fixture copy of that release's compose profiles."""
    m = machine(tmp)
    (tmp / "results/src").mkdir(parents=True)
    (tmp / "results/src/1.7.0").symlink_to(FIXTURES / "radiance-src-1.7.0")
    return m


def env_value(out, name):
    """NAME's value on the dry-run line that sets it."""
    line = next(l for l in out.splitlines() if f" {name}=" in f" {l}")
    return gpulab.shlex.split(line[line.index(f"{name}="):])[0].split("=", 1)[1]


class Flags(unittest.TestCase):
    def test_compose_command_keeps_the_production_flags_and_drops_what_a_run_sets(self):
        flags = gpulab.compose_flags(COMPOSE)
        self.assertEqual(flags[:2], ["--tp", "2"])
        for gone in ("--model", "--host", "--port", "--api-key"):
            self.assertNotIn(gone, flags)
        self.assertIn("--prefix-cache-mib", flags)
        self.assertEqual(flags[-2:], ["--max-num-batched-tokens", "2048"])

    def test_kl_mode_drops_speculation_and_prefix_cache_with_their_values(self):
        kl = gpulab.drop_flags(gpulab.compose_flags(COMPOSE), gpulab.NOT_IN_KL)
        self.assertNotIn("--num-speculative-tokens", kl)
        self.assertNotIn("--prefix-cache-mib", kl)
        self.assertNotIn("3", kl)          # the value went with its flag
        self.assertIn("--max-num-batched-tokens", kl)

    def test_a_compose_file_without_a_command_is_refused(self):
        with self.assertRaises(gpulab.Refused):
            gpulab.compose_flags("services:\n  radiance:\n    image: x\n")

    def test_the_real_1_7_0_compose_parses(self):
        f = FIXTURES / "radiance-src-1.7.0/deploy/compose/flashnext.yaml"
        self.assertIn("--tp-wire", gpulab.compose_flags(f.read_text()))

    def test_api_key_env_is_dropped_with_its_value(self):
        flags = gpulab.compose_flags(COMPOSE.replace("--api-key ${RADIANCE_API_KEY:?set it}",
                                                     "--api-key-env RADIANCE_API_KEY"))   # radiance 1.15.1 on
        self.assertNotIn("--api-key-env", flags)
        self.assertNotIn("RADIANCE_API_KEY", flags)
        self.assertEqual(flags[:2], ["--tp", "2"])


class Refusals(unittest.TestCase):
    def test_unknown_release_is_refused_by_name(self):
        with self.assertRaisesRegex(gpulab.Refused, "9.9.9"):
            gpulab.release("9.9.9")

    def test_machine_config_missing_a_key_is_refused(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "m.json"
            p.write_text("{}")
            with self.assertRaisesRegex(gpulab.Refused, "locks"):
                gpulab.load_machine(p)

    def test_arm_spec(self):
        self.assertEqual(gpulab.parse_arm("base=/m.rad"), ("base", Path("/m.rad"), None))
        self.assertEqual(gpulab.parse_arm("ours=/m.rad@/h"), ("ours", Path("/m.rad"), Path("/h")))
        with self.assertRaises(gpulab.Refused):
            gpulab.parse_arm("/m.rad")


class DryRun(unittest.TestCase):
    def run_cli(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = gpulab.main(list(args))
        return rc, out.getvalue()

    def test_speed_dry_run_names_release_pin_distinct_prompts_and_mode(self):
        with tempfile.TemporaryDirectory() as t:
            m = machine(Path(t))
            rc, out = self.run_cli("--machine", str(m), "--dry-run", "speed", "--release", "1.7.0", "--model",
                                   "/m.rad", "--profile", "flashnext", "--label", "x", "--mode", "mtp")
            self.assertEqual(rc, 0)
            self.assertIn("RADIANCE_PIN='1.7.0 1e968f6e1d86e2544455b00e9e57c09690d9ea10'", out)
            self.assertIn("SPEED_CSTEP2_DISTINCT=1", out)
            self.assertIn("SPEED_CSTEP2_LEVELS='1 8 16'", out)
            self.assertIn("would take locks", out)

    def test_accept_requires_corpus_and_dry_run_wires_explicit_steps(self):
        with tempfile.TemporaryDirectory() as t:
            m = machine(Path(t))
            err = io.StringIO()
            argv = ["--machine", str(m), "--dry-run", "speed", "--release", "1.7.0", "--model",
                    "/m.rad", "--profile", "flashnext", "--label", "accept", "--mode", "accept"]
            with contextlib.redirect_stderr(err):
                rc, _ = self.run_cli(*argv)
            self.assertEqual(rc, 2)
            self.assertIn("accept_corpus", err.getvalue())
            config = json.loads(m.read_text())
            config["accept_corpus"] = str(Path(t) / "corpus.jsonl")
            m.write_text(json.dumps(config))
            rc, out = self.run_cli(*argv)
            self.assertEqual(rc, 0)
            self.assertIn("SPEED_STEPS=accept", out)
            self.assertIn("SPEED_ACCEPT_MAX_TOKENS=256", out)
            self.assertIn("SPEED_ACCEPT_REPEAT_FIRST=20", out)
            self.assertIn("SPEED_ACCEPT_CORPUS=", out)
            self.assertIn("--max-num-seqs 16", out)

    def test_ab_dry_run_runs_one_pass_per_arm_in_order_with_its_extra_flags(self):
        with tempfile.TemporaryDirectory() as t:
            m = machine(Path(t))
            rc, out = self.run_cli("--machine", str(m), "--dry-run", "ab", "--release", "1.7.0", "--profile",
                                   "flashnext", "--arm",
                                   "base=/b.rad", "--arm", "ours=/o.rad@/home", "--extra", "ours=--host-pool-mib 11793")
            self.assertEqual(rc, 0)
            passes = [l for l in out.splitlines() if "run_pass.sh" in l]
            self.assertEqual(len(passes), 2)
            self.assertIn("/b.rad", passes[0])
            self.assertIn("/home", passes[1])
            self.assertIn("--host-pool-mib 11793", passes[1])
            self.assertNotIn("11793", passes[0])

    def test_speed_mt_overrides_the_modes_decode_tokens(self):
        with tempfile.TemporaryDirectory() as t:
            m = machine(Path(t))
            rc, out = self.run_cli("--machine", str(m), "--dry-run", "speed", "--release", "1.7.0", "--model",
                                   "/m.rad", "--profile", "flashnext", "--label", "x", "--mode", "full", "--mt", "10000")
            self.assertEqual(rc, 0)
            self.assertIn("SPEED_CSTEP2_MT=10000", out)

    def test_speed_mt_outside_its_range_is_refused(self):
        with tempfile.TemporaryDirectory() as t:
            m = machine(Path(t))
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.run_cli("--machine", str(m), "--dry-run", "speed", "--release", "1.7.0", "--model",
                             "/m.rad", "--profile", "flashnext", "--label", "x", "--mt", "5")

    def test_kl_passes_env_to_the_engine_container(self):
        # gpu-lab kl accepted --env and dropped it, so ROCR_VISIBLE_DEVICES never reached the container (2026-11-17)
        with tempfile.TemporaryDirectory() as t:
            m = machine(Path(t))
            data = json.loads(m.read_text()); data["kl_refs"] = {"r": t}; m.write_text(json.dumps(data))
            rc, out = self.run_cli("--machine", str(m), "--dry-run", "kl", "--release", "1.7.0", "--model",
                                   "/m.rad", "--profile", "flashnext", "--label", "x", "--ref", "r",
                                   "--env", "ROCR_VISIBLE_DEVICES=1")
            self.assertEqual(rc, 0)
            self.assertIn("KLD_CONTAINER_ENV=ROCR_VISIBLE_DEVICES=1", out)

    def test_kl_dry_run_refuses_an_unknown_reference(self):
        with tempfile.TemporaryDirectory() as t:
            m = machine(Path(t))
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc, _ = self.run_cli("--machine", str(m), "--dry-run", "kl", "--release", "1.7.0", "--model",
                                     "/m.rad", "--profile", "flashnext", "--label", "x", "--ref", "nope")
            self.assertEqual(rc, 2)
            self.assertIn("nope", err.getvalue())


class Queue(unittest.TestCase):
    CFG = {"release": "1.7.0", "kernel_card": "card", "kernel_lock": "/l.lock", "models": {"mini": "/m.rad"},
           "setups": {"tp2": {"extra": "", "profile": "flashnext"}, "bare": {"extra": ""}}, "kl_ref": "ref64"}

    def test_a_kbench_request_with_an_env_is_refused_not_ignored(self):
        # kbench env comes from the queue config; a request's env used to be dropped silently (2026-11-17)
        cfg = {**self.CFG, "kbench": {"build-hip/b": {"env": {}}}, "devcheck": "build-hip/d", "build_image": "img"}
        with self.assertRaisesRegex(workqueue.Refused, "kbench does not take env"):
            workqueue.command("kbench", {"job": "kbench", "binary": "build-hip/b", "env": ["x"]}, "/wt", cfg, Path("/l"))

    def test_an_unknown_request_key_is_refused_by_name(self):
        with self.assertRaisesRegex(workqueue.Refused, "speed does not take colour"):
            workqueue.command("speed", {"job": "speed", "model": "mini", "setup": "tp2", "label": "x", "colour": 1},
                              "/wt", self.CFG, Path("/l"))

    def test_a_speed_request_passes_mt_through(self):
        argv, _ = workqueue.command("speed", {"model": "mini", "setup": "tp2", "home": "none", "label": "x",
                                              "mode": "full", "mt": 10000}, "/wt", self.CFG, "/wt/log")
        self.assertEqual(argv[argv.index("--mt") + 1], "10000")

    def test_accept_mode_is_allowed(self):
        argv, _ = workqueue.command("speed", {"model": "mini", "setup": "tp2", "home": "none", "label": "x",
                                              "mode": "accept"}, "/wt", self.CFG, "/wt/log")
        self.assertEqual(argv[argv.index("--mode") + 1], "accept")

    def test_a_non_integer_mt_is_refused(self):
        with self.assertRaisesRegex(workqueue.Refused, "mt"):
            workqueue.command("speed", {"model": "mini", "setup": "tp2", "home": "none", "label": "x",
                                        "mode": "full", "mt": "10000; rm"}, "/wt", self.CFG, "/wt/log")

    def test_a_setup_without_flags_takes_its_profile(self):
        argv, _ = workqueue.command("kl", {"model": "mini", "setup": "tp2", "home": "none", "label": "x"}, "/wt",
                                    self.CFG, "/wt/log")
        self.assertEqual(argv[argv.index("--profile") + 1], "flashnext")
        self.assertNotIn("--flags", argv)

    def test_a_setup_with_neither_flags_nor_profile_is_refused_by_name(self):
        with self.assertRaisesRegex(workqueue.Refused, "'bare' has neither flags nor a profile"):
            workqueue.command("speed", {"model": "mini", "setup": "bare", "home": "none", "label": "x"}, "/wt",
                              self.CFG, "/wt/log")

    def test_a_request_with_flags_needs_no_profile(self):
        argv, _ = workqueue.command("speed", {"model": "mini", "setup": "bare", "home": "none", "label": "x",
                                              "flags": "--tp 1"}, "/wt", self.CFG, "/wt/log")
        self.assertEqual(argv[argv.index("--flags") + 1], "--tp 1")
        self.assertNotIn("--profile", argv)

    def test_a_kl_request_without_kl_ref_in_the_config_is_refused(self):
        cfg = {k: v for k, v in self.CFG.items() if k != "kl_ref"}
        with self.assertRaisesRegex(workqueue.Refused, "kl_ref"):
            workqueue.command("kl", {"model": "mini", "setup": "tp2", "home": "none", "label": "x"}, "/wt", cfg,
                              "/wt/log")


class QueueBadValues(unittest.TestCase):
    """A request with a value of the wrong type is refused by name; the loop never dies on one."""
    CFG = Queue.CFG

    def refuse(self, req, says, job="speed"):
        with self.assertRaisesRegex(workqueue.Refused, says):
            workqueue.command(job, req, "/wt", self.CFG, "/wt/log")

    def base(self, **kw):
        return {"model": "mini", "setup": "tp2", "home": "none", "label": "x", **kw}

    def test_a_non_object_env_is_refused_by_name(self):
        for env in ([1], "A=1", 3):
            self.refuse(self.base(env=env), "env must be an object")

    def test_unhashable_names_are_refused_by_name(self):
        for key in ("model", "setup", "home"):
            self.refuse(self.base(**{key: ["x"]}), f"{key} must be a name")
        self.refuse(self.base(release=["2.1.0"]), "release must match")
        self.refuse({"groups": "all"}, "groups must be a list", job="suites")

    def test_a_request_that_is_not_an_object_is_refused_and_the_loop_lives(self):
        with tempfile.TemporaryDirectory() as t:
            q = Path(t, ".gpu-lab")
            q.mkdir()
            for i, body in enumerate(([1, 2], {"job": ["speed"]}, {"job": "speed", "model": "mini", "setup": "tp2",
                                                                    "home": "none", "label": "x", "env": [1]})):
                (q / f"req-{i}.json").write_text(json.dumps(body))
            served = 0
            while (req := workqueue.next_request(t, "gpu")) is not None:   # unhashable job: no TypeError here
                with contextlib.redirect_stderr(io.StringIO()):
                    workqueue.serve_one(t, req, self.CFG)                  # nor here
                served += 1
            self.assertEqual(served, 3)
            for i in range(3):
                res = json.loads((q / f"res-{i}.json").read_text())
                self.assertEqual(res["rc"], 2)
                self.assertIn("refused", res["tail"])

    def test_the_setup_extra_comes_before_the_requests(self):
        cfg = dict(self.CFG, setups={"tp2": {"profile": "flashnext", "extra": "--gpu-headroom-mib 96"}})
        argv, _ = workqueue.command("speed", self.base(extra="--gpu-headroom-mib 3072"), "/wt", cfg, "/wt/log")
        self.assertEqual(argv[argv.index("--extra") + 1], "--gpu-headroom-mib 96 --gpu-headroom-mib 3072")

    def test_a_fleet_entry_profile_passes(self):
        cfg = dict(self.CFG, setups={"tp2": {"profile": "tp2:flashnext"}})
        argv, _ = workqueue.command("speed", self.base(release="2.1.0"), "/wt", cfg, "/wt/log")
        self.assertEqual(argv[argv.index("--profile") + 1], "tp2:flashnext")
        cfg = dict(self.CFG, setups={"tp2": {"profile": "tp2:"}})
        with self.assertRaisesRegex(workqueue.Refused, "setup profile"):
            workqueue.command("speed", self.base(), "/wt", cfg, "/wt/log")


class QueueAbi(unittest.TestCase):
    """A per-release radiance prefix; a home: self request whose plugin was built against another ABI is refused."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        self.p17, self.p21 = t / "prefix-1.7.0", t / "src-2.1.0"
        (self.p17 / "include/radiance").mkdir(parents=True)
        (self.p17 / "include/radiance/rad_abi.h").write_text("#define RAD_ABI_VERSION 17u\n")   # an install
        (self.p21 / "abi").mkdir(parents=True)
        (self.p21 / "abi/rad_abi.h").write_text("/* x */\n#define RAD_ABI_VERSION 40u\n")       # a source tree
        self.wt = t / "wt"
        (self.wt / "build-hip/home/kernels").mkdir(parents=True)
        self.cfg = dict(Queue.CFG, build_image="build:1",
                        radiance_prefix={"1.7.0": str(self.p17), "2.1.0": str(self.p21)})

    def tearDown(self):
        self.tmp.cleanup()

    def speed(self, release, cfg=None):
        return workqueue.command("speed", {"model": "mini", "setup": "tp2", "home": "self", "label": "x",
                                           "release": release}, str(self.wt), cfg or self.cfg, self.wt / "log")

    def record(self, release, abi):
        (self.wt / workqueue.BUILD_RECORD).write_text(json.dumps({"release": release, "abi": abi}))

    def test_a_build_compiles_against_its_releases_prefix_and_records_the_abi(self):
        argv, _ = workqueue.command("build", {"release": "2.1.0"}, str(self.wt), self.cfg, self.wt / "log")
        self.assertIn(f"{self.p21}:/stage-prefix:ro", argv)
        self.assertIn('{"release": "2.1.0", "abi": 40}', argv[-1])
        self.assertIn(f"> /work/{workqueue.BUILD_RECORD}", argv[-1])
        argv, _ = workqueue.command("build", {}, str(self.wt), self.cfg, self.wt / "log")   # the queue's release
        self.assertIn(f"{self.p17}:/stage-prefix:ro", argv)

    def test_a_prefix_whose_abi_is_not_the_releases_is_refused(self):
        cfg = dict(self.cfg, radiance_prefix={"2.1.0": str(self.p17)})
        with self.assertRaisesRegex(workqueue.Refused, "defines plugin ABI 17, radiance 2.1.0 has ABI 40"):
            workqueue.command("build", {"release": "2.1.0"}, str(self.wt), cfg, self.wt / "log")
        with self.assertRaisesRegex(workqueue.Refused, "no prefix for radiance 1.9.0"):
            workqueue.command("build", {"release": "1.9.0"}, str(self.wt), self.cfg, self.wt / "log")

    def test_a_plugin_built_against_another_abi_is_refused_before_anything_runs(self):
        self.record("1.7.0", 17)
        with self.assertRaisesRegex(workqueue.Refused, r"built against radiance 1.7.0 \(plugin ABI 17\); radiance "
                                                       "2.1.0 has ABI 40"):
            self.speed("2.1.0")
        argv, _ = self.speed("1.7.0")
        self.assertEqual(argv[argv.index("--home") + 1], str(self.wt / "build-hip/home"))

    def test_without_a_record_one_prefix_still_works_for_its_release_and_a_mapping_refuses(self):
        one = dict(self.cfg, radiance_prefix=str(self.p17))
        self.speed("1.7.0", one)
        with self.assertRaisesRegex(workqueue.Refused, "the radiance prefix .* \\(plugin ABI 17\\)"):
            self.speed("2.1.0", one)
        with self.assertRaisesRegex(workqueue.Refused, "request a build"):
            self.speed("1.7.0")

    def test_home_none_needs_no_abi(self):
        argv, _ = workqueue.command("speed", {"model": "mini", "setup": "tp2", "home": "none", "label": "x",
                                              "release": "2.1.0"}, str(self.wt), self.cfg, self.wt / "log")
        self.assertNotIn("--home", argv)


class KernelBench(unittest.TestCase):
    """kbench / kbench-trace: the binary and its env come from the queue config; the session is gpu-lab's own."""
    CFG = {"kernel_card": "0000:aa:00.0", "kernel_lock": "/l.lock", "build_image": "build:1",
           "trace_image": "build-prof:1", "devcheck": "build-hip/devcheck",
           "kbench": {"build-hip/bench/kb": {"env": {"KB_ITERS": "10"}}, "build-hip/bench/plain": {}}}

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.wt = Path(self.tmp.name)
        (self.wt / "build-hip/bench").mkdir(parents=True)
        (self.wt / "build-hip/bench/kb").write_text("")
        (self.wt / "build-hip/bench/plain").write_text("")
        self.logdir = self.wt / ".gpu-lab/logs-1"

    def tearDown(self):
        self.tmp.cleanup()

    def test_a_kbench_request_runs_the_configured_binary_with_its_env_in_the_session(self):
        argv, env = workqueue.command("kbench", {"binary": "build-hip/bench/kb", "args": ["--n", "4"]}, str(self.wt),
                                      self.CFG, self.logdir)
        self.assertEqual(Path(argv[2]), HERE / "session.sh")
        self.assertEqual(argv[3:7], ["0000:aa:00.0", "/l.lock", str(self.logdir), "--"])
        self.assertEqual(argv[7:], [str(HERE / "in_container.sh"), "env", "KB_ITERS=10", "build-hip/bench/kb",
                                    "--n", "4"])
        self.assertEqual(env, {"GPU_LAB_CARD_SCOPED": "1", "GPU_LAB_IMAGE": "build:1",
                               "GPU_LAB_DEVCHECK": "build-hip/devcheck"})

    def test_a_kbench_binary_without_env_runs_bare(self):
        argv, _ = workqueue.command("kbench", {"binary": "build-hip/bench/plain"}, str(self.wt), self.CFG, self.logdir)
        self.assertEqual(argv[7:], [str(HERE / "in_container.sh"), "build-hip/bench/plain"])

    def test_kbench_trace_runs_under_rocprofv3_in_the_trace_image(self):
        argv, env = workqueue.command("kbench-trace", {"binary": "build-hip/bench/kb"}, str(self.wt), self.CFG,
                                      self.logdir)
        self.assertEqual(env["GPU_LAB_IMAGE"], "build-prof:1")
        tail = argv[argv.index("rocprofv3"):]
        self.assertEqual(tail[tail.index("-d") + 1], "/work/.gpu-lab/logs-1/trace")
        self.assertEqual(tail[-2:], ["--", "build-hip/bench/kb"])

    def test_a_kbench_binary_not_in_the_config_is_refused_by_name(self):
        (self.wt / "build-hip/bench/other").write_text("")
        with self.assertRaisesRegex(workqueue.Refused, "'build-hip/bench/other' is not in the queue config"):
            workqueue.command("kbench", {"binary": "build-hip/bench/other"}, str(self.wt), self.CFG, self.logdir)

    def test_a_configured_kbench_binary_that_is_not_built_is_refused(self):
        (self.wt / "build-hip/bench/kb").unlink()
        with self.assertRaisesRegex(workqueue.Refused, "request a build first"):
            workqueue.command("kbench", {"binary": "build-hip/bench/kb"}, str(self.wt), self.CFG, self.logdir)

    def test_a_configured_kbench_path_outside_the_worktree_is_refused(self):
        for path in ("/usr/bin/true", "../elsewhere/kb"):
            cfg = dict(self.CFG, kbench={path: {}})
            with self.assertRaisesRegex(workqueue.Refused, "kbench binary"):
                workqueue.command("kbench", {"binary": path}, str(self.wt), cfg, self.logdir)

    def test_a_kbench_env_value_with_a_shell_character_is_refused(self):
        cfg = dict(self.CFG, kbench={"build-hip/bench/kb": {"env": {"KB": "1; rm"}}})
        with self.assertRaisesRegex(workqueue.Refused, "NAME=plain-value"):
            workqueue.command("kbench", {"binary": "build-hip/bench/kb"}, str(self.wt), cfg, self.logdir)

    def test_a_session_needs_devcheck_in_the_config(self):
        cfg = {k: v for k, v in self.CFG.items() if k != "devcheck"}
        with self.assertRaisesRegex(workqueue.Refused, "devcheck"):
            workqueue.command("kbench", {"binary": "build-hip/bench/kb"}, str(self.wt), cfg, self.logdir)

    def test_the_old_plugin_specific_job_names_are_refused_by_name(self):
        for job in ("perfmoe", "perfmoe-trace"):
            with self.assertRaisesRegex(workqueue.Refused, f"unknown job '{job}'"):
                workqueue.command(job, {"args": []}, str(self.wt), self.CFG, self.logdir)


@unittest.skipUnless(shutil.which("bash"), "bash is not on PATH")
class Scripts(unittest.TestCase):
    """The shell scripts refuse a missing setting by name before touching a card or Docker."""

    def run_script(self, script, args, env):
        keep = {k: v for k, v in os.environ.items() if not k.startswith(("GPU_LAB_", "KLD_"))}
        return subprocess.run(["bash", str(HERE / script)] + args, env={**keep, **env}, capture_output=True,
                              text=True, timeout=30)

    def test_session_refuses_without_an_image(self):
        with tempfile.TemporaryDirectory() as t:
            r = self.run_script("session.sh", ["0000:ff:1f.7", f"{t}/l", f"{t}/o", "--", "true"],
                                {"GPU_LAB_DEVCHECK": "d"})
        self.assertEqual(r.returncode, 2)
        self.assertIn("GPU_LAB_IMAGE", r.stderr)

    def test_session_refuses_a_card_that_is_not_there(self):
        with tempfile.TemporaryDirectory() as t:
            r = self.run_script("session.sh", ["0000:ff:1f.7", f"{t}/l", f"{t}/o", "--", "true"],
                                {"GPU_LAB_IMAGE": "i", "GPU_LAB_DEVCHECK": "d"})
            self.assertFalse(Path(t, "o").exists())   # nothing written, no lock taken
        self.assertEqual(r.returncode, 2)
        self.assertIn("no amdgpu card at 0000:ff:1f.7", r.stderr)

    def test_kld_score_has_no_default_flags(self):
        with tempfile.TemporaryDirectory() as t:
            r = self.run_script("kld/kld_score.sh", [t, f"{t}/out.json"], {"KLD_MODEL": "/m.rad", "KLD_IMAGE": "i"})
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("KLD_FLAGS", r.stderr)

    def test_kld_score_with_a_config_takes_no_flags(self):
        with tempfile.TemporaryDirectory() as t:
            Path(t, "c.yaml").write_text("models:\n  m:\n    model: /models/m.rad\n")
            env = {"KLD_MODEL": "/m.rad", "KLD_IMAGE": "i", "KLD_CONFIG": f"{t}/c.yaml"}
            flags = self.run_script("kld/kld_score.sh", [t, f"{t}/out.json"], {**env, "KLD_FLAGS": "--tp 1"})
            extra = self.run_script("kld/kld_score.sh", [t, f"{t}/out.json", "--tp", "1"], env)
            missing = self.run_script("kld/kld_score.sh", [t, f"{t}/out.json"], {**env, "KLD_CONFIG": f"{t}/no.yaml"})
        for r in (flags, extra):
            self.assertEqual(r.returncode, 1)
            self.assertIn("KLD_CONFIG is set: radiance 2.x takes its settings only from the file", r.stderr)
        self.assertIn(f"no such configuration file: {t}/no.yaml", missing.stderr)

    def run_pass(self, t, env):
        """run_pass.sh up to its setting checks: stub docker and journalctl (it refuses before using either)."""
        t = Path(t)
        (t / "bin").mkdir(exist_ok=True)
        for tool in ("docker", "journalctl"):
            (t / "bin" / tool).write_text("#!/bin/sh\nexit 1\n")
            (t / "bin" / tool).chmod(0o755)
        (t / "m.rad").write_text("")
        base = {"PATH": f"{t / 'bin'}{os.pathsep}{os.environ['PATH']}", "RADIANCE_PIN": "2.1.0 abc",
                "RADIANCE_SRC": str(t / "src")}
        return self.run_script("harness/tools/gates/speed/run_pass.sh", [str(t / "m.rad"), "x", str(t / "out")],
                               {**base, **env})

    @unittest.skipUnless(all(shutil.which(x) for x in ("curl", "jq", "flock", "awk")), "curl, jq, flock or awk missing")
    def test_run_pass_with_a_config_refuses_flags_another_port_and_bad_levels(self):
        with tempfile.TemporaryDirectory() as t:
            cfg = Path(t, "c.yaml")
            cfg.write_text("server:\n  host: 0.0.0.0\n  port: 8100\nmodels:\n  m:\n    model: /models/m.rad\n")
            flags = self.run_pass(t, {"SPEED_CONFIG": str(cfg), "SPEED_FLAGS": "--tp 1"})
            port = self.run_pass(t, {"SPEED_CONFIG": str(cfg), "SPEED_PORT": "8200"})
            levels = self.run_pass(t, {"SPEED_FLAGS": "", "SPEED_CSTEP2_LEVELS": "1,2"})
            ok = self.run_pass(t, {"SPEED_CONFIG": str(cfg)})
        self.assertEqual(flags.returncode, 2)
        self.assertIn("SPEED_FLAGS and SPEED_EXTRA_FLAGS must be empty", flags.stderr)
        self.assertIn("does not listen on port 8200", port.stderr)
        self.assertIn("SPEED_CSTEP2_LEVELS is whole numbers", levels.stderr)
        self.assertIn("RADIANCE_SRC has no scripts/ident.sh", ok.stderr)   # past every setting check

    @unittest.skipUnless(all(shutil.which(x) for x in ("curl", "jq", "flock", "awk")), "curl, jq, flock or awk missing")
    def test_run_pass_contract_step_needs_its_runner_and_contract(self):
        with tempfile.TemporaryDirectory() as t:
            runner, contract = Path(t, "runner"), Path(t, "c.yaml")
            runner.write_text("#!/bin/sh\nexit 0\n")
            runner.chmod(0o755)
            contract.write_text("contract: 1\n")
            base = {"SPEED_FLAGS": "", "SPEED_STEPS": "contract"}
            no_bin = self.run_pass(t, base)
            no_file = self.run_pass(t, {**base, "SPEED_CONTRACT_BIN": str(runner), "SPEED_CONTRACT": f"{t}/none.yaml"})
            ok = self.run_pass(t, {**base, "SPEED_CONTRACT_BIN": str(runner), "SPEED_CONTRACT": str(contract)})
            all_steps = self.run_pass(t, {"SPEED_FLAGS": ""})   # contract is opt-in: "all" does not ask for it
        self.assertIn("contract requires an executable SPEED_CONTRACT_BIN", no_bin.stderr)
        self.assertIn("contract requires a readable SPEED_CONTRACT", no_file.stderr)
        self.assertIn("RADIANCE_SRC has no scripts/ident.sh", ok.stderr)
        self.assertIn("RADIANCE_SRC has no scripts/ident.sh", all_steps.stderr)


class Profiles(unittest.TestCase):
    """The production flags come from a named release profile (or --flags), never from a default."""

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = gpulab.main(list(args))
        return rc, out.getvalue(), err.getvalue()

    def test_speed_without_a_profile_or_flags_is_refused(self):
        with tempfile.TemporaryDirectory() as t, self.assertRaises(SystemExit):
            self.run_cli("--machine", str(machine(Path(t))), "--dry-run", "speed", "--release", "1.7.0", "--model",
                         "/m.rad", "--label", "x")

    def test_kl_without_a_profile_or_flags_is_refused(self):
        with tempfile.TemporaryDirectory() as t, self.assertRaises(SystemExit):
            self.run_cli("--machine", str(machine(Path(t))), "--dry-run", "kl", "--release", "1.7.0", "--model",
                         "/m.rad", "--label", "x", "--ref", "ref64")

    def test_ab_without_a_profile_is_refused(self):
        with tempfile.TemporaryDirectory() as t, self.assertRaises(SystemExit):
            self.run_cli("--machine", str(machine(Path(t))), "--dry-run", "ab", "--release", "1.7.0", "--arm",
                         "base=/b.rad")

    def test_speed_flags_come_from_the_chosen_profile(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out, _ = self.run_cli("--machine", str(machine_with_1_7_0_tree(Path(t))), "--dry-run", "speed",
                                      "--release", "1.7.0", "--model", "/m.rad", "--profile", "qwen3.8-27b-fp8",
                                      "--label", "x")
        self.assertEqual(rc, 0)
        self.assertEqual(env_value(out, "SPEED_FLAGS"), "--tp 2 --max-num-seqs 32 --max-model-len 200000 "
                                                        "--kv-cache-dtype fp8")

    def test_kl_flags_come_from_the_chosen_dense_profile(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out, _ = self.run_cli("--machine", str(machine_with_1_7_0_tree(Path(t))), "--dry-run", "kl",
                                      "--release", "1.7.0", "--model", "/m.rad", "--profile", "qwen3.8-27b-fp8",
                                      "--label", "x", "--ref", "ref64")
        self.assertEqual(rc, 0)
        self.assertEqual(env_value(out, "KLD_FLAGS"), "--tp 2 --max-num-seqs 32 --max-model-len 200000 "
                                                      "--kv-cache-dtype fp8")

    def test_kl_flags_from_an_moe_profile_keep_its_placement_and_drop_what_kl_mode_refuses(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out, _ = self.run_cli("--machine", str(machine_with_1_7_0_tree(Path(t))), "--dry-run", "kl",
                                      "--release", "1.7.0", "--model", "/m.rad", "--profile", "flashnext",
                                      "--label", "x", "--ref", "ref64")
        self.assertEqual(rc, 0)
        self.assertEqual(env_value(out, "KLD_FLAGS"), "--tp 2 --tp-wire wht6 --max-num-seqs 8 --max-model-len 200000 "
                                                      "--placement expert_tiered --host-pool-mib 12288 "
                                                      "--gpu-headroom-mib 96 --kv-cache-dtype fp8 "
                                                      "--max-num-batched-tokens 2048")

    def test_a_profile_the_release_lacks_is_refused_by_name_before_any_lock(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out, err = self.run_cli("--machine", str(machine_with_1_7_0_tree(Path(t))), "--dry-run", "speed",
                                        "--release", "1.7.0", "--model", "/m.rad", "--profile", "nope", "--label", "x")
        self.assertEqual(rc, 2)
        self.assertIn("no compose profile 'nope'", err)
        self.assertIn("flashnext, qwen3.8-27b-fp8", err)
        self.assertNotIn("would take locks", out)

    def test_flags_replace_the_profile(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out, _ = self.run_cli("--machine", str(machine(Path(t))), "--dry-run", "speed", "--release", "1.7.0",
                                      "--model", "/m.rad", "--flags", "--tp 1 --max-num-seqs 4", "--label", "x")
        self.assertEqual(rc, 0)
        self.assertEqual(env_value(out, "SPEED_FLAGS"), "--tp 1 --max-num-seqs 4")

    def test_a_yaml_only_release_runs_from_a_config_file_not_flags(self):
        # was: 2.x refused outright (no harness could pass it a YAML file); now --flags become the file's keys
        with tempfile.TemporaryDirectory() as t:
            rc, out, err = self.run_cli("--machine", str(machine(Path(t))), "--dry-run", "speed", "--release", "2.1.0",
                                        "--model", "/m.rad", "--flags", "--tp 1", "--label", "x")
        self.assertEqual(rc, 0, err)
        self.assertEqual(env_value(out, "SPEED_FLAGS"), "")
        self.assertTrue(env_value(out, "SPEED_CONFIG").endswith("x.radiance.yaml"))
        self.assertIn("    tp: 1\n", out)


def machine_with_2x_tree(tmp, tags=("2.1.0",)):
    """A machine config whose 2.x source trees hold the fixture copy of v2.1.0's fleet files; a .git marker so a
    non-dry run takes them for checkouts."""
    m = machine(tmp)
    for tag in tags:
        tree = tmp / "results/src" / tag
        tree.mkdir(parents=True)
        (tree / ".git").write_text("fixture\n")
        (tree / "deploy").symlink_to(FIXTURES / "radiance-src-2.1.0/deploy")
    return m


def printed_yaml(out, label=""):
    """The configuration a dry run prints between '# would write ...:' and '# would check it' (the first, or the
    one of the run labelled `label`)."""
    return out.split(f"{'/' + label if label else ''}.radiance.yaml:\n", 1)[1].split("# would check it", 1)[0]


def dry_passes(out):
    """Each run_pass.sh a dry run prints, in order: label -> (its environment, its SPEED_CONTRACT_ARGS words)."""
    found = {}
    for line in out.splitlines():
        if "run_pass.sh" in line:
            words = gpulab.shlex.split(line)
            i = next(k for k, w in enumerate(words) if w.endswith("run_pass.sh"))
            env = dict(w.split("=", 1) for w in words[:i])
            found[words[i + 2]] = (env, gpulab.shlex.split(env.get("SPEED_CONTRACT_ARGS", "")))
    return found


class Config2x(unittest.TestCase):
    """radiance 2.x: a profile is a fleet entry; each run's settings are one dict written as a one-model YAML."""

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = gpulab.main(list(args))
        return rc, out.getvalue(), err.getvalue()

    def speed(self, t, *extra, release="2.1.0", profile="tp2:flashnext", mode="full"):
        return self.run_cli("--machine", str(machine_with_2x_tree(Path(t), ("2.0.0", "2.1.0"))), "--dry-run", "speed",
                            "--release", release, "--model", "/models/m.rad", "--profile", profile, "--label", "x",
                            "--mode", mode, *extra)

    def test_the_fleet_entry_mode_and_extra_merge_into_one_file_with_no_key_twice(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out, err = self.speed(t, "--extra", "--gpu-headroom-mib 3072 --max-num-seqs 4 "
                                                    "--num-speculative-tokens 2 --kernels /plugins/kernels -v")
        self.assertEqual(rc, 0, err)
        text = printed_yaml(out)
        doc = gpulab.read_yaml(text, "printed")          # refuses a key given twice, as radiance does
        m = doc["models"]["m"]
        self.assertEqual(list(doc["models"]), ["m"])
        self.assertEqual(m["aliases"], ["q"])
        self.assertEqual(m["model"], "/models/m.rad")
        self.assertEqual(m["tp"], "2")
        self.assertEqual(m["kv-cache-dtype"], "i8")                  # the profile's own
        self.assertEqual(m["max-num-seqs"], "4")                     # --extra over the profile's 8
        self.assertEqual(m["num-speculative-tokens"], "2")           # --extra over mode full's 0 over the profile's 3
        self.assertEqual(doc["memory"], {"gpu-headroom-mib": "3072"})   # over the fleet's memory: 160
        self.assertEqual(doc["server"], {"host": "0.0.0.0", "port": "8100", "kernels": "/plugins/kernels",
                                         "log": "debug"})
        self.assertEqual(doc["scheduler"], {"stuck-exit": "60s"})
        for key in ("max-num-seqs", "num-speculative-tokens", "gpu-headroom-mib", "model"):
            self.assertEqual(sum(l.split(":")[0].strip() == key for l in text.splitlines()), 1, key)
        self.assertNotIn("api-key", text)                            # the fleet's server: block is not used
        self.assertIn("--config /etc/radiance/radiance.yaml --check", out)
        self.assertLess(out.index("--check"), out.index("would take locks"))

    def test_the_mode_without_extra_overrides_the_profile(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out, err = self.speed(t, mode="mtp")
        self.assertEqual(rc, 0, err)
        m = gpulab.read_yaml(printed_yaml(out), "printed")["models"]["m"]
        self.assertEqual(m["max-num-seqs"], "16")                    # mode mtp over the profile's 8
        self.assertEqual(m["num-speculative-tokens"], "3")           # the profile's speculation stays on
        self.assertEqual(env_value(out, "SPEED_CSTEP2_LEVELS"), "1 8 16")

    def test_2_0_0_gets_no_stuck_exit_key(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out, err = self.speed(t, release="2.0.0")
        self.assertEqual(rc, 0, err)
        self.assertNotIn("scheduler", gpulab.read_yaml(printed_yaml(out), "printed"))

    def test_a_setting_the_release_removed_is_refused_by_name_before_any_lock(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out, err = self.speed(t, "--extra", "--prefix-cache-host-mib 8192")
        self.assertEqual(rc, 2)
        self.assertIn("--prefix-cache-host-mib is gone in radiance 2.1.0", err)
        self.assertNotIn("would take locks", out)

    def test_what_a_run_sets_itself_is_refused_in_overrides(self):
        for extra in ("--model /x.rad", "--port 9000", "--served-model-name x", "--kld-out /x"):
            with tempfile.TemporaryDirectory() as t:
                rc, _, err = self.speed(t, "--extra", extra)
            self.assertEqual(rc, 2, extra)
            self.assertIn(extra.split()[0], err)

    def test_profiles_the_release_lacks_are_refused_by_name(self):
        for profile, says in (("flashnext", "FLEET:ENTRY"), ("tp2:nope", "no entry models.nope; it has: flashnext, "),
                              ("tp9:flashnext", "no fleet 'tp9'"), ("tp1:x", "it has: tp2")):
            with tempfile.TemporaryDirectory() as t:
                rc, out, err = self.speed(t, profile=profile)
            self.assertEqual(rc, 2, profile)
            self.assertIn(says, err)
            self.assertNotIn("would take locks", out)

    def test_kl_config_has_the_kld_keys_no_speculation_and_no_prefix_cache(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out, err = self.run_cli("--machine", str(machine_with_2x_tree(Path(t))), "--dry-run", "kl",
                                        "--release", "2.1.0", "--model", "/models/m.rad", "--profile", "tp2:flashnext",
                                        "--label", "x", "--ref", "ref64", "--extra", "--max-num-seqs 2")
        self.assertEqual(rc, 0, err)
        doc = gpulab.read_yaml(printed_yaml(out), "printed")
        m = doc["models"]["m"]
        self.assertEqual(m["num-speculative-tokens"], "0")
        self.assertNotIn("prefix-cache-mib", m)
        self.assertEqual((m["kld-ref"], m["kld-out"]), ("/data/ref", "/data/out/kl-x.json"))
        self.assertEqual(m["max-num-seqs"], "2")
        self.assertNotIn("server", doc)                              # KL mode serves nothing
        self.assertEqual(env_value(out, "KLD_FLAGS"), "")
        self.assertTrue(env_value(out, "KLD_CONFIG").endswith("kl-x.radiance.yaml"))

    def test_a_fleet_entry_takes_its_defaults_and_replaces_the_card_pair_it_states_half_of(self):
        fleet = ("server:\n  host: \"::\"\nmemory:\n  gpu-headroom-mib: 160\n  host-headroom-mib: 4096\n"
                 "defaults:\n  max-num-seqs: 4\n  kv-cache-dtype: i8\nmodels:\n  a:\n    model: /models/a.rad\n"
                 "    kv-cache-dtype: bf16\n    gpu-memory-mib: 20000\n    ttl: 30s\n    lora:\n    - x\n    - y\n"
                 "    flex:\n      kv:\n        min-tokens: 4096\n  b:\n    model: /models/b.rad\n")
        with tempfile.TemporaryDirectory() as t:
            tree = Path(t)
            (tree / "deploy/compose").mkdir(parents=True)
            (tree / "deploy/compose/f.radiance.yaml").write_text(fleet)
            a = gpulab.fleet_profile(tree, "f:a", dry=False)
            b = gpulab.fleet_profile(tree, "f:b", dry=False)
        self.assertEqual(a, {"host-headroom-mib": "4096", "max-num-seqs": "4", "kv-cache-dtype": "bf16",
                             "gpu-memory-mib": "20000", "lora": ["x", "y"], "flex": {"kv": {"min-tokens": "4096"}}})
        self.assertEqual(b["gpu-headroom-mib"], "160")               # b states neither half: the memory level's pair
        text = gpulab.config_text({"model": "/models/a.rad", **a}, {}, "test")
        self.assertEqual(gpulab.read_yaml(text, "written")["models"]["m"]["flex"], {"kv": {"min-tokens": "4096"}})

    def test_flags_become_keys(self):
        keys = gpulab.flag_keys(["--tp", "2", "--enforce-eager", "--lora", "a", "--lora", "b", "--seed=-1", "-vv",
                                 "--max-num-seqs", "8", "--max-num-seqs", "16"], {}, "2.1.0", "test")
        self.assertEqual(keys, {"tp": "2", "enforce-eager": True, "lora": ["a", "b"], "seed": "-1", "log": "trace",
                                "max-num-seqs": "16"})
        with self.assertRaisesRegex(gpulab.Refused, "'tp' is not a flag"):
            gpulab.flag_keys(["tp", "2"], {}, "2.1.0", "test")

    def test_dotted_flags_become_nested_model_keys(self):
        keys = gpulab.flag_keys(["--flex.kv.max-tokens", "16384", "--tp", "2", "--flex.kv.min-tokens=4096",
                                 "--flex.mode", "x"], {}, "2.1.0", "test")
        self.assertEqual(keys, {"flex": {"kv": {"max-tokens": "16384", "min-tokens": "4096"}, "mode": "x"}, "tp": "2"})
        text = gpulab.config_text({"model": "/m.rad", **keys}, {}, "test")
        self.assertEqual(gpulab.read_yaml(text, "written")["models"]["m"]["flex"]["kv"],
                         {"max-tokens": "16384", "min-tokens": "4096"})
        for flag, says in (("--http-threads.x", "http-threads is a server or memory key"),
                           ("--gpu-headroom-mib.card", "gpu-headroom-mib is a server or memory key"),
                           ("--model.path", "model is set by gpu-lab"), ("--kld-out.x", "kld-out is set by gpu-lab"),
                           ("--flex..kv", "is not a flag"), ("--flex.", "is not a flag")):
            with self.subTest(flag=flag), self.assertRaisesRegex(gpulab.Refused, says):
                gpulab.flag_keys([flag, "1"], {}, "2.1.0", "test")

    def test_a_nested_override_keeps_the_profiles_other_nested_keys(self):
        base = {"flex": {"kv": {"min-tokens": "4096"}, "mode": "a"}, "tp": "2"}
        keys = gpulab.run_keys(base, [("--extra", "--flex.kv.max-tokens 16384 --flex.mode b")], {}, "2.1.0")
        self.assertEqual(keys, {"flex": {"kv": {"min-tokens": "4096", "max-tokens": "16384"}, "mode": "b"}, "tp": "2"})
        self.assertEqual(base["flex"]["kv"], {"min-tokens": "4096"})   # the profile itself is not changed

    def test_the_yaml_reader_refuses_what_it_does_not_read(self):
        for text, says in (("a: 1\na: 2\n", "a is given twice"), ("a: &x 1\n", "does not read"),
                           ("a:\n  <<: *x\n", "does not read"), ("- a\n", "not a 'key: value' line"), ("a:\n", "a has no value"),
                           ("a: {b: 1}\n", "does not read"), ("a:\n    b: 1\n  c: 2\n", "indentation")):
            with self.assertRaisesRegex(gpulab.Refused, says):
                gpulab.read_yaml(text, "t")

    def test_the_1_x_flag_path_is_unchanged(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out, _ = self.run_cli("--machine", str(machine_with_1_7_0_tree(Path(t))), "--dry-run", "speed",
                                      "--release", "1.7.0", "--model", "/m.rad", "--profile", "flashnext",
                                      "--label", "x", "--extra", "--gpu-headroom-mib 3072")
        self.assertEqual(rc, 0)
        self.assertNotIn("SPEED_CONFIG", out)
        self.assertNotIn("--check", out)
        self.assertEqual(env_value(out, "SPEED_EXTRA_FLAGS"), "--num-speculative-tokens 0 --gpu-headroom-mib 3072")


@unittest.skipUnless(shutil.which("flock"), "flock is not on PATH")
class Check2x(unittest.TestCase):
    """The release image's `radiance --config FILE --check` runs before any lock is taken (a fake docker here)."""
    FAKE_DOCKER = """#!/bin/sh
# fake docker: records its arguments and whether the session's lock is free while it runs
if flock -n "$FAKE_LOCK" true; then state=free; else state=held; fi
printf '%s lock=%s\\n' "$*" "$state" >> "$FAKE_LOG"
case "$*" in *--check*) [ -z "$FAKE_REFUSE" ] || { echo "$FAKE_REFUSE" >&2; exit 2; } ;; esac
exit 0
"""
    FAKE_RUN_PASS = """#!/bin/sh
# fake run_pass.sh: records the configuration it was given and whether the lock is held
if flock -n "$FAKE_LOCK" true; then state=free; else state=held; fi
printf 'run_pass lock=%s SPEED_FLAGS=[%s]\\n' "$state" "$SPEED_FLAGS" >> "$FAKE_LOG"
cat "$SPEED_CONFIG" >> "$FAKE_LOG"
"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        self.machine = machine_with_2x_tree(t)
        self.lock = json.loads(self.machine.read_text())["locks"][0]
        (t / "bin").mkdir()
        for name, body in (("docker", self.FAKE_DOCKER), ("run_pass.sh", self.FAKE_RUN_PASS)):
            (t / "bin" / name).write_text(body)
            (t / "bin" / name).chmod(0o755)
        (t / "models").mkdir()
        (t / "models/m.rad").write_text("")
        self.log = t / "calls.log"
        self.env = {"PATH": f"{t / 'bin'}{os.pathsep}{os.environ['PATH']}", "FAKE_LOCK": self.lock,
                    "FAKE_LOG": str(self.log), "FAKE_REFUSE": ""}
        self.saved = {k: os.environ.get(k) for k in self.env}
        os.environ.update(self.env)
        self.run_pass, gpulab.RUN_PASS = gpulab.RUN_PASS, t / "bin/run_pass.sh"

    def tearDown(self):
        gpulab.RUN_PASS = self.run_pass
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def speed(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = gpulab.main(["--machine", str(self.machine), "speed", "--release", "2.1.0", "--model",
                              str(Path(self.tmp.name) / "models/m.rad"), "--profile", "tp2:flashnext", "--label", "x",
                              "--mode", "ident"])
        return rc, err.getvalue()

    def test_the_check_runs_before_the_lock_and_the_pass_gets_the_checked_file(self):
        rc, err = self.speed()
        self.assertEqual(rc, 0, err)
        log = self.log.read_text()
        check = next(l for l in log.splitlines() if "--check" in l)
        self.assertIn("lock=free", check)                            # before any lock was taken
        self.assertIn("--pull never --network none", check)          # no pull, no card, nothing served
        self.assertIn("stilldeadcode/radiance:2.1.0 --config /etc/radiance/radiance.yaml --check", check)
        self.assertIn("run_pass lock=held SPEED_FLAGS=[]", log)
        self.assertLess(log.index("--check"), log.index("run_pass"))
        self.assertIn("  m:\n    aliases: [q]\n    model: /models/m.rad\n", log)

    def test_a_refused_check_takes_no_lock_and_runs_no_pass(self):
        os.environ["FAKE_REFUSE"] = "radiance.yaml:9: models.m.kv-cache-dtype: fp8 is not allowed here"
        rc, err = self.speed()
        self.assertEqual(rc, 2)
        self.assertIn("--check refused the configuration (exit 2)", err)
        self.assertIn("fp8 is not allowed here", err)
        self.assertNotIn("run_pass", self.log.read_text())
        self.assertNotIn("waiting for", err)                         # the session never asked for a lock


class FakeServer:
    """A local HTTP server answering /v1/ requests the way it is told: 'ok' (a reply with content that depends on the
    question and temperature), '404' (radiance 2.x for a model id the file does not name), or 'null' (200, no
    content)."""

    def __init__(self, how):
        import http.server
        import threading
        server = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                server.models.append(json.loads(body or b"{}").get("model"))
                if how == "404":
                    code, reply = 404, {"error": {"message": "model 'm' is not served here", "code": 404}}
                else:
                    text = None if how == "null" else f"answer to {hash(body) & 0xffff:x}"
                    code, reply = 200, {"choices": [{"message": {"content": text}, "text": text}]}
                data = json.dumps(reply).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        self.models = []
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


CHECKED_RUN = HERE / "harness/tools/gates/speed/checked_run.py"
IDENT_2_1_0 = FIXTURES / "radiance-src-2.1.0/scripts/ident.sh"


@unittest.skipUnless(all(shutil.which(t) for t in ("sh", "curl", "jq", "sha256sum")), "sh, curl, jq or sha256sum missing")
class IdentGuard(unittest.TestCase):
    """radiance's ident.sh hashes `.choices[0].message.content` without looking at the reply. The harness runs it
    under checked_run.py, which fails the step unless every request answered 200 with content."""

    def run_with(self, how, *cmd):
        server = FakeServer(how)
        try:
            r = subprocess.run([sys.executable, str(CHECKED_RUN), *cmd], env={**os.environ, "P": str(server.port)},
                               capture_output=True, text=True, timeout=120)
        finally:
            server.close()
        return r, server.models

    def test_the_bare_script_passes_a_404_server_silently(self):
        # why the guard exists: six identical hashes (of `null`) from a server that served nothing
        server = FakeServer("404")
        try:
            r = subprocess.run(["sh", str(IDENT_2_1_0)], env={**os.environ, "P": str(server.port)},
                               capture_output=True, text=True, timeout=120)
        finally:
            server.close()
        hashes = summarize.parse_ident(r.stdout)
        self.assertEqual(r.returncode, 0)
        self.assertEqual(len(hashes), 6)
        self.assertEqual(len(set(hashes)), 1)

    def test_negative_control_ident_against_a_404_server_fails(self):
        r, models = self.run_with("404", "sh", str(IDENT_2_1_0))
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        self.assertIn("gpu-lab: FAILED: 6 of 6 request(s)", r.stdout)
        self.assertIn("answered 404", r.stdout)
        self.assertEqual(set(models), {"m"})                         # ident.sh asks for m: the entry gpu-lab writes

    def test_positive_control_ident_against_a_serving_server_passes(self):
        r, _ = self.run_with("ok", "sh", str(IDENT_2_1_0))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        hashes = summarize.parse_ident(r.stdout)
        self.assertEqual(len(hashes), 6)
        self.assertEqual(len(set(hashes)), 6)                        # the fake answers each question and temperature
        self.assertIn("gpu-lab: all 6 request(s) to the server answered 200", r.stdout)

    def test_a_reply_without_content_fails(self):
        r, _ = self.run_with("null", "sh", str(IDENT_2_1_0))
        self.assertEqual(r.returncode, 3)
        self.assertIn("answered 200 with no content", r.stdout)

    def test_a_cstep2_style_request_whose_body_is_discarded_is_checked_by_status(self):
        script = ('curl -s -m 10 -o /dev/null "http://127.0.0.1:$P/v1/completions" -H "Content-Type: application/json"'
                  ' -d "{\\"model\\":\\"q\\",\\"prompt\\":\\"x\\"}"')
        bad, _ = self.run_with("404", "sh", "-c", script)
        good, _ = self.run_with("ok", "sh", "-c", script)
        self.assertEqual(bad.returncode, 3)
        self.assertIn("/v1/completions answered 404", bad.stdout)
        self.assertEqual(good.returncode, 0, good.stdout + good.stderr)

    def test_a_script_that_asks_nothing_fails_and_a_failing_script_keeps_its_code(self):
        r, _ = self.run_with("ok", "sh", "-c", "echo nothing asked")
        self.assertEqual(r.returncode, 3)
        self.assertIn("no request to a /v1/ URL", r.stdout)
        r, _ = self.run_with("ok", "sh", "-c", 'curl -s -o /dev/null "http://127.0.0.1:$P/v1/completions" -d "{}"; exit 7')
        self.assertEqual(r.returncode, 7)

    def test_run_pass_runs_ident_and_cstep2_under_the_guard(self):
        script = (HERE / "harness/tools/gates/speed/run_pass.sh").read_text()
        self.assertIn('step ident    900  env P="$P" python3 "$here/checked_run.py" sh "$S/ident.sh"', script)
        self.assertIn('python3 "$here/checked_run.py" sh "$cstep2_sh"', script)


class Releases(unittest.TestCase):
    def test_the_table_knows_2_1_0_at_its_tag(self):
        table = json.loads((HERE / "releases.json").read_text())
        self.assertEqual(table["2.1.0"]["commit"], "2a2b756371c26f2768b8d129a098df275ace2c73")
        self.assertEqual(table["2.1.0"]["abi"], 40)
        self.assertEqual(table["1.9.0"]["abi"], 24)


class Summarize(unittest.TestCase):
    """Expert share, slab slots and residency are optional: a dense model's pass has none of them."""
    DENSE = FIXTURES / "dense-pass"

    def test_a_dense_model_pass_summarizes_without_expert_fields(self):
        metrics = summarize.load_pass(str(self.DENSE))["metrics"]
        self.assertEqual([k for k in metrics if "expert" in k or "slab" in k or "resident" in k], [])
        self.assertEqual(metrics["decode ms/step C=1"], 14.02)
        self.assertEqual(metrics["startup VRAM already held MiB"], 812.0)   # the same report's other rows stay

    def test_the_summarize_command_renders_a_dense_pass(self):
        r = subprocess.run([sys.executable, str(HERE / "harness/tools/gates/speed/summarize.py"), "--all",
                            str(self.DENSE)], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("| decode ms/step C=8 | 17.10 |", r.stdout)
        self.assertNotIn("expert", r.stdout)
        self.assertNotIn("slab", r.stdout)

    def test_an_moe_log_still_reports_its_expert_share_and_slab(self):
        log = summarize.parse_log(
            "    experts           17.13 GiB   74% of it\n"
            "I[0] mover: 14485 slab slots (64 shadow, 320 more kept free out of a loan), 10146 pinned pool slots, "
            "3.44 GiB static vram\n")
        self.assertEqual(log["experts_gib"], [17.13])
        self.assertEqual(log["slab_slots"], {0: (14485, 10146)})

    def test_sizes_are_read_in_the_unit_radiance_printed(self):
        # radiance prints a size in B/KiB/MiB/GiB/TiB, switching to GiB at 1 GiB: a card already holding more than
        # 1 GiB printed "already held 1.25 GiB", which the MiB-only pattern never matched
        log = summarize.parse_log((FIXTURES / "vram-budget-gib.log").read_text())
        self.assertEqual(log["held_mib"], [1280.0])
        self.assertEqual(log["experts_gib"], [0.625])       # 640.00 MiB: under 1 GiB, printed in MiB
        self.assertAlmostEqual(log["kv_gib"][0], 900 / 1024)
        self.assertEqual(summarize.parse_log("  already held  512 KiB\n    experts  0 B\n"),
                         {"held_mib": [0.5], "experts_gib": [0.0], "kv_gib": [], "slab_slots": {}})

    def test_a_pass_with_a_gib_log_reports_its_held_vram_and_expert_share(self):
        with tempfile.TemporaryDirectory() as t:
            shutil.copytree(self.DENSE, t, dirs_exist_ok=True)
            shutil.copy(FIXTURES / "vram-budget-gib.log", Path(t, "server.log"))
            metrics = summarize.load_pass(t)["metrics"]
        self.assertEqual(metrics["startup VRAM already held MiB"], 1280.0)
        self.assertEqual(metrics["expert share of VRAM GiB/card"], 0.625)

    def test_moe_stats_still_report_residency(self):
        res = summarize.residency({"experts": {"layer_units": [0, 4, 4], "layer_resident": [0, 4, 2],
                                               "routed": 10, "routed_res": 8}})
        self.assertEqual(res["resident_frac"], 0.75)
        self.assertEqual(res["weakest_layer_frac"], 0.5)
        self.assertIsNone(summarize.residency({"steps": 1}))


def cstep2_pass(tmp, levels, recorded, busy=()):
    """A pass dir whose server log holds ident's 6 requests, then cstep2's in level order: level C's requests all
    admitted together (one ttft, C/10 s) and lasting C s; `recorded` goes into pass.json as cstep2_levels."""
    lines = [f"I req i{k} done gen=100 ttft=0.050s e2e 1.00s" for k in range(6)]
    out = ["C        steps       tok   tok/step    ms/step   accept%"]
    for c in levels:
        if c in busy:
            out.append(f"C={c} busy")
            continue
        lines += [f"I req c{c}-{k} done gen=1500 ttft={c / 10:.3f}s e2e {c:.2f}s" for k in range(c)]
        out.append(f"{c:<4} {100:9d} {100 * c:9d} {float(c):10.3f} {10 + c:10.2f} {0.0:9.1f}")
    (tmp / "steps").mkdir()
    (tmp / "steps/cstep2.txt").write_text("\n".join(out) + "\n")
    (tmp / "server.log").write_text("\n".join(lines) + "\n")
    p = {"label": "c", "verdict": "valid", "reasons": []}
    if recorded is not None:
        p["cstep2_levels"] = recorded
    (tmp / "pass.json").write_text(json.dumps(p))
    (tmp / "windows.txt").write_text(f"ident 0 10\ncstep2 10 {10 + sum(levels) + 1}\n")


class Cstep2Levels(unittest.TestCase):
    """The server's per-request log is split into cstep2's levels in the order they ran, not a fixed 1/2/4/8."""

    def test_full_mode_levels_from_pass_json(self):
        with tempfile.TemporaryDirectory() as t:
            cstep2_pass(Path(t), [1, 2, 3, 4, 8], [1, 2, 3, 4, 8])
            p = summarize.load_pass(t)
            levels = summarize.cstep2_levels(Path(t, "server.log").read_text(), (10, 29), [1, 2, 3, 4, 8])
        for c in (1, 2, 3, 4, 8):
            self.assertEqual(levels[c]["ttft"], [c / 10] * c)
        self.assertEqual([n for n in p["notes"] if "split" in n], [])   # 1/2/4/8 read level 3 into "C=4"
        self.assertEqual(p["stalled"]["decode ms/step C=3"], "")

    def test_mtp_mode_levels(self):
        with tempfile.TemporaryDirectory() as t:
            cstep2_pass(Path(t), [1, 8, 16], [1, 8, 16])
            levels = summarize.cstep2_levels(Path(t, "server.log").read_text(), None, [1, 8, 16])
        self.assertEqual(levels[16]["ttft"], [1.6] * 16)

    def test_an_old_pass_falls_back_to_the_output_order_without_busy_levels(self):
        with tempfile.TemporaryDirectory() as t:
            cstep2_pass(Path(t), [1, 2, 3, 4], None, busy=(2,))
            self.assertEqual(summarize.levels_ran({}, summarize.parse_cstep2(Path(t, "steps/cstep2.txt").read_text())),
                             [1, 3, 4])
            p = summarize.load_pass(t)
        self.assertEqual([n for n in p["notes"] if "split" in n], [])
        self.assertIn("cstep2 C=2: busy", p["notes"])

    def test_every_measured_level_is_disk_flagged(self):
        m, stalled, notes = {"decode ms/step C=3": 12.0}, {}, []
        summarize.flag_disk([{"t": 105.0, "server_read_mb_s": 80.0}], {"cstep2-c3": (100.0, 110.0)}, {}, m, stalled,
                            notes)
        self.assertEqual(stalled["decode ms/step C=3"], "disk 80 MB/s")

    def test_run_pass_records_the_levels_it_ran(self):
        script = (HERE / "harness/tools/gates/speed/run_pass.sh").read_text()
        expr = '($levels | split(" ") | map(select(. != "") | tonumber))'
        self.assertIn(f"cstep2_levels: {expr}", script)
        self.assertIn('levels_run=$SPEED_CSTEP2_LEVELS', script)
        if shutil.which("jq"):
            r = subprocess.run(["jq", "-cn", "--arg", "levels", "1 2 3 4 8", expr], capture_output=True, text=True)
            self.assertEqual(r.stdout.strip(), "[1,2,3,4,8]")
            r = subprocess.run(["jq", "-cn", "--arg", "levels", "", expr], capture_output=True, text=True)
            self.assertEqual(r.stdout.strip(), "[]")


@unittest.skipUnless(shutil.which("bash"), "bash is not on PATH")
class Services(unittest.TestCase):
    """The session restarts only the services it stopped (a fake systemctl here)."""
    FAKE = """#!/bin/sh
# fake systemctl --user: units listed in $FAKE_ACTIVE are running; every call is logged
shift
echo "$*" >> "$FAKE_LOG"
case "$1" in is-active) case " $FAKE_ACTIVE " in *" $3 "*) exit 0 ;; esac; exit 3 ;; esac
exit 0
"""

    def test_a_service_that_was_off_stays_off(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            (t / "bin").mkdir()
            (t / "bin/systemctl").write_text(self.FAKE)
            (t / "bin/systemctl").chmod(0o755)
            m = json.loads(machine(t).read_text())
            m["stop_user_services"] = ["tts.service", "idle.service"]
            env = {"PATH": f"{t / 'bin'}{os.pathsep}{os.environ['PATH']}", "FAKE_LOG": str(t / "log"),
                   "FAKE_ACTIVE": "tts.service"}
            saved = {k: os.environ.get(k) for k in env}
            os.environ.update(env)
            try:
                with contextlib.redirect_stderr(io.StringIO()), gpulab.gpu_session(m, dry=False):
                    pass
            finally:
                for k, v in saved.items():
                    os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)
            calls = (t / "log").read_text().splitlines()
        self.assertIn("stop tts.service", calls)
        self.assertIn("start tts.service", calls)
        self.assertNotIn("stop idle.service", calls)
        self.assertNotIn("start idle.service", calls)


class Locks(unittest.TestCase):
    def test_locks_are_taken_in_order_and_released(self):
        with tempfile.TemporaryDirectory() as t:
            m = json.loads(machine(Path(t)).read_text())
            with gpulab.gpu_session(m, dry=False):
                probe = subprocess.run(["flock", "-n", m["locks"][1], "true"])
                self.assertNotEqual(probe.returncode, 0)   # held by the session
            probe = subprocess.run(["flock", "-n", m["locks"][1], "true"])
            self.assertEqual(probe.returncode, 0)          # released



class ContractWiring(unittest.TestCase):
    """gpu-lab contract serves the model as a speed pass does and runs the contract runner as the pass's only step;
    gpu-lab kernels runs rad-kbench on one named card through kernel_contract.py."""

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = gpulab.main(list(args))
        return rc, out.getvalue(), err.getvalue()

    def contract(self, t, *extra, contract="fast", model="/models/m.rad"):
        return self.run_cli("--machine", str(machine_with_2x_tree(Path(t))), "--dry-run", "contract", "--release",
                            "2.1.0", "--model", model, "--profile", "tp2:flashnext", "--label", "c",
                            "--contract", contract, *extra)

    def sparse_model(self, t, mib):
        path = Path(t) / "m.rad"
        with path.open("wb") as f:
            f.truncate(mib * 2**20)
        return str(path)

    def test_an_overlay_is_mounted_in_every_pass_and_its_config_check(self):
        with tempfile.TemporaryDirectory() as t:
            model = self.sparse_model(t, 2 * 14174)
            server = Path(t, "ov/opt/radiance/bin/radiance")
            server.parent.mkdir(parents=True)
            server.write_bytes(b"patched")
            rc, out, err = self.contract(t, "--overlay", str(Path(t, "ov")), model=model)
        self.assertEqual(rc, 0, err)
        mount = f"{server.resolve()}:/opt/radiance/bin/radiance"
        checks = [l for l in out.splitlines() if "would check it" in l]
        self.assertTrue(checks and all(f"-v {mount}:ro" in l for l in checks))   # the patched binary checks the file
        runs = [l for l in out.splitlines() if "run_pass.sh" in l]
        self.assertEqual(len(runs), 2)
        self.assertTrue(all(f"SPEED_MOUNTS={mount}" in l for l in runs))
        with tempfile.TemporaryDirectory() as t:
            rc, out, err = self.contract(t, "--overlay", str(Path(t, "missing")))
        self.assertEqual(rc, 2)
        self.assertIn("no opt/radiance directory", err)

    def test_fast_runs_a_main_and_a_small_kv_pass_in_one_session_and_merges_them(self):
        with tempfile.TemporaryDirectory() as t:
            model = self.sparse_model(t, 2 * 14174)   # the 27B: 14174 MiB of file a card at tp 2
            rc, out, err = self.contract(t, model=model)
            day = gpulab.day_dir(gpulab.load_machine(Path(t) / "machine.json"))
        self.assertEqual(rc, 0, err)
        passes = dry_passes(out)
        self.assertEqual(list(passes), ["c", "c-kv"])
        main, kv = passes["c"][1], passes["c-kv"][1]
        self.assertNotIn("preemption", main[main.index("--only"):])
        self.assertIn("cancel", main[main.index("--only"):])
        self.assertEqual(kv[kv.index("--only"):kv.index("--only") + 3], ["--only", "preemption", "--max-num-seqs"])
        self.assertEqual(gpulab.read_yaml(printed_yaml(out, "c"), "c")["memory"], {"gpu-headroom-mib": "160"})
        self.assertIn("would size the -kv pass's card reserve from " + str(day / "c/metrics-ready.txt"), out)
        self.assertEqual(out.count("would take locks"), 1)
        locked = out.index("would take locks")
        self.assertEqual(out[:locked].count("would check it"), 2)    # every pass's file, before the lock
        self.assertEqual(out[locked:].count("would check it"), 1)    # the -kv file again, once it is sized
        merge = next(l for l in out.splitlines() if " verdict " in l and "gpu-lab-contract" in l)
        self.assertEqual(gpulab.shlex.split(merge)[2:], [str(day / "c/contract/result.json"),
                                                         str(day / "c-kv/contract/result.json"),
                                                         "--out", str(day / "c/contract/merged.json")])

    def test_a_tp_pass_is_judged_at_the_machine_files_stated_link_unless_told_otherwise(self):
        with tempfile.TemporaryDirectory() as t:
            stated, bare, bad = Path(t, "stated.json"), Path(t, "bare.json"), Path(t, "bad.json")
            stated.write_text('{"project_link_gbps": 27.5}')
            bare.write_text("{}")
            bad.write_text('{"project_link_gbps": "fast"}')
            self.assertEqual(gpulab.link_projection(None, stated, 2), ["--project-link-gbps", "27.5"])
            self.assertEqual(gpulab.link_projection(40.0, stated, 2), ["--project-link-gbps", "40.0"])
            self.assertEqual(gpulab.link_projection(None, stated, 1), [])     # TP1 moves nothing over a link
            self.assertEqual(gpulab.link_projection(None, bare, 2), [])       # judged at the measured link
            with self.assertRaises(gpulab.Refused):
                gpulab.link_projection(None, bad, 2)

    def test_a_single_card_pass_is_priced_at_the_machine_files_kernel_card(self):
        with tempfile.TemporaryDirectory() as t:
            named, bare = Path(t, "named.json"), Path(t, "bare.json")
            named.write_text('{"kernel_card": "0000:aa:00.0"}')
            bare.write_text("{}")
            one = gpulab.argparse.Namespace(env=["ROCR_VISIBLE_DEVICES=1"])
            self.assertEqual(gpulab.single_card(one, named, 1), ["--card", "0000:aa:00.0"])
            self.assertEqual(gpulab.single_card(one, named, 2), [])     # a TP step waits on its slowest rank
            self.assertEqual(gpulab.single_card(one, bare, 1), [])      # no card named: the slowest card's floor
            # no visibility selection: the server may run on any card, so no card is assumed
            self.assertEqual(gpulab.single_card(gpulab.argparse.Namespace(env=[]), named, 1), [])

    def test_the_kv_pass_reserve_grows_by_the_main_pass_kv_beyond_its_target(self):
        # the real 2.1.0 27B TP2 /metrics: 16831715328 B of KV a card for 870192 tokens; 2048 tokens are kept, so
        # floor((16831715328 - 2048 * 16831715328 / 870192) / 2**20) = 16014 MiB more is reserved, over 160
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            (d / "metrics-ready.txt").write_text((HERE / "fixtures/metrics-2.1.0-27b-tp2.txt").read_text())
            self.assertEqual(gpulab.kv_layer({"gpu-headroom-mib": "160"}, d, dry=False), "--gpu-headroom-mib 16174")
            self.assertEqual(gpulab.kv_layer({}, d, dry=False), "--gpu-headroom-mib 16110")
            self.assertEqual(gpulab.kv_layer({"gpu-memory-mib": "20000"}, d, dry=False), "--gpu-memory-mib 3986")

    def test_fixed_kv_costs_are_read_from_radiances_own_refusal(self):
        log = HERE / "fixtures/server-2.1.0-27b-kv-fixed-costs.log"   # the 27B's -kv server, 2026-11-19
        self.assertAlmostEqual(gpulab.fixed_kv_costs(log), 2.29 * 2**30)
        with tempfile.TemporaryDirectory() as t:
            Path(t, "server.log").write_text("E startup stopped: out of memory\n")
            self.assertEqual(gpulab.fixed_kv_costs(Path(t, "server.log")), 0)
            self.assertEqual(gpulab.fixed_kv_costs(Path(t, "absent.log")), 0)

    def test_the_kv_pass_keeps_its_fixed_costs_and_a_slack_when_it_knows_them(self):
        # 2.29 GiB fixed + 2048 tokens at (16831715328 - fixed) / 870192 B + 16 MiB kept of 16831715328 B:
        # floor((16831715328 - keep) / 2**20) = 13658 MiB more reserved, over 160
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            (d / "metrics-ready.txt").write_text((HERE / "fixtures/metrics-2.1.0-27b-tp2.txt").read_text())
            self.assertEqual(gpulab.kv_layer({"gpu-headroom-mib": "160"}, d, False, fixed=2.29 * 2**30),
                             "--gpu-headroom-mib 13818")

    def test_a_kv_pass_refused_for_its_fixed_costs_runs_once_more_sized_for_them(self):
        refusal = (HERE / "fixtures/server-2.1.0-27b-kv-fixed-costs.log").read_text()
        main = [{"check": "cache", "point": "*", "rule": "*", "status": "untested"}]
        kv = [{"check": "preemption", "point": "requests=8", "rule": "preempted", "status": "pass"}]
        with tempfile.TemporaryDirectory() as t:
            rc, out, err, ran, day = self.run_passes(t, [0, 1, 0], [main, [], kv], logs={"c-kv": refusal})
            merged = json.loads((day / "c/contract/merged.json").read_text())
        self.assertEqual(ran, ["c", "c-kv", "c-kv2"], err)
        self.assertIn("c-kv needs 2.29 GiB of fixed KV costs a card; again as c-kv2", err)
        self.assertEqual(gpulab.read_yaml(self.checked[-1], "c-kv2")["memory"], {"gpu-headroom-mib": "13818"})
        self.assertEqual([s["path"] for s in merged["sources"]], [str(day / "c/contract/result.json"),
                                                                 str(day / "c-kv2/contract/result.json")])
        self.assertEqual(rc, 3)   # cache untested: incomplete

    def test_a_kv_pass_refused_for_another_reason_ends_the_command(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out, err, ran, day = self.run_passes(t, [0, 1], [[], []], logs={"c-kv": "E no model started\n"})
        self.assertEqual((rc, ran), (1, ["c", "c-kv"]))
        self.assertIn("the contract pass c-kv is not valid (exit 1", err)

    def test_a_main_pass_without_kv_metrics_refuses_the_kv_pass_by_name(self):
        with tempfile.TemporaryDirectory() as t:
            Path(t, "metrics-ready.txt").write_text("vllm:num_requests_running 0\n")
            with self.assertRaisesRegex(gpulab.Refused, "radiance:kv_cache_max_bytes and radiance:kv_cache_max_tokens"):
                gpulab.kv_layer({}, Path(t), dry=False)

    def test_only_preemption_still_runs_a_main_pass_to_size_the_kv_pass_from(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out, err = self.contract(t, "--only", "preemption")
        self.assertEqual(rc, 0, err)
        passes = dry_passes(out)
        self.assertEqual(list(passes), ["c", "c-kv"])
        self.assertEqual(passes["c"][1][passes["c"][1].index("--only"):][:2], ["--only", "preemption"])

    def test_full_adds_the_soak_tier(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out, err = self.contract(t, contract="full")
        self.assertEqual(rc, 0, err)
        passes = dry_passes(out)
        self.assertEqual(list(passes), ["c", "c-kv", "c-soak"])
        env, args = passes["c-soak"]
        self.assertEqual(env["SPEED_CONTRACT"], str((HERE.parent / "contract/contracts/soak.yaml").resolve()))
        self.assertNotIn("--only", args)
        self.assertNotIn("soak", passes["c"][1])

    def test_full_with_a_draft_depth_adds_a_spec_pass_and_the_main_pass_runs_without(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out, err = self.contract(t, "--spec-depth", "3", contract="full")
        self.assertEqual(rc, 0, err)
        passes = dry_passes(out)
        self.assertEqual(list(passes), ["c", "c-kv", "c-spec3", "c-soak"])
        spec = passes["c-spec3"][1]
        self.assertEqual(spec[spec.index("--spec-depth"):spec.index("--spec-depth") + 5],
                         ["--spec-depth", "3", "--only", "spec", "decode"])
        self.assertEqual(gpulab.read_yaml(printed_yaml(out, "c-spec3"), "s")["models"]["m"]["num-speculative-tokens"],
                         "3")
        main = passes["c"][1]
        self.assertEqual(main[main.index("--spec-depth") + 1], "0")
        self.assertIn("decode", main[main.index("--only"):])
        self.assertNotIn("spec", main[main.index("--only"):])
        self.assertEqual(gpulab.read_yaml(printed_yaml(out, "c"), "c")["models"]["m"]["num-speculative-tokens"], "0")

    def test_only_cache_is_one_main_pass(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out, err = self.contract(t, "--only", "cache", contract="full")
        self.assertEqual(rc, 0, err)
        passes = dry_passes(out)
        self.assertEqual(list(passes), ["c"])
        self.assertEqual(passes["c"][1][passes["c"][1].index("--only"):][:2], ["--only", "cache"])

    def run_passes(self, t, rcs, cells, logs=None, extra=()):
        """gpu-lab contract (not a dry run) with run_pass.sh and radiance --check faked: pass i exits rcs[i] and
        leaves cells[i] as its contract result (and logs[label] as its server.log)."""
        machine = machine_with_2x_tree(Path(t))
        model, ran, self.checked = self.sparse_model(t, 64), [], []

        def speed_pass(m, tag, model, home, label, mode, extra, dry, flags, env=(), mt=None, config=None,
                       contract=None, overlay=()):
            d = gpulab.day_dir(m) / label
            if d.exists():   # run_pass.sh refuses to overwrite a pass directory
                return 2, d
            (d / "contract").mkdir(parents=True)
            (d / "contract/rc").write_text("0\n")
            result = {"contract": {"name": "fast", "sha256": "h"}, "cells": cells[len(ran)]}
            (d / "contract/result.json").write_text(json.dumps(result))
            (d / "metrics-ready.txt").write_text((HERE / "fixtures/metrics-2.1.0-27b-tp2.txt").read_text())
            (d / "server.log").write_text((logs or {}).get(label, ""))
            ran.append(label)
            return rcs[len(ran) - 1], d

        with unittest.mock.patch.object(gpulab, "speed_pass", speed_pass), \
                unittest.mock.patch.object(gpulab, "check_config",
                                           lambda tag, path, text, mounts, dry: self.checked.append(text)):
            rc, out, err = self.run_cli("--machine", str(machine), "contract", "--release", "2.1.0", "--model",
                                        model, "--profile", "tp2:flashnext", "--label", "c", "--contract", "fast",
                                        *extra)
        return rc, out, err, ran, gpulab.day_dir(gpulab.load_machine(machine))

    def test_the_exit_is_the_merged_verdict_of_the_passes(self):
        def cell(check, point, rule, status):
            return {"check": check, "point": point, "rule": rule, "status": status}
        main = [cell("cache", "prefix=1", "hit", "pass"), cell("preemption", "*", "*", "untested")]
        kv = [cell("cache", "*", "*", "untested"), cell("preemption", "requests=8", "preempted", "pass")]
        with tempfile.TemporaryDirectory() as t:
            rc, out, err, ran, day = self.run_passes(t, [0, 0], [main, kv])
            merged = json.loads((day / "c/contract/merged.json").read_text())
        self.assertEqual((rc, ran), (0, ["c", "c-kv"]), err)
        self.assertEqual(merged["verdict"], "pass")
        self.assertEqual(len(self.checked), 3)   # c and c-kv before the lock, c-kv again sized
        self.assertEqual(gpulab.read_yaml(self.checked[-1], "c-kv")["memory"], {"gpu-headroom-mib": "16174"})
        self.assertEqual([s["path"] for s in merged["sources"]], [str(day / "c/contract/result.json"),
                                                                 str(day / "c-kv/contract/result.json")])

    def test_an_overlay_record_is_written_after_the_passes_not_before(self):
        main = [{"check": "cache", "point": "prefix=1", "rule": "hit", "status": "pass"}]
        with tempfile.TemporaryDirectory() as t:
            server = Path(t, "ov/opt/radiance/bin/radiance")
            server.parent.mkdir(parents=True)
            server.write_bytes(b"patched")
            rc, out, err, ran, day = self.run_passes(t, [0, 0], [main, main], extra=("--overlay", str(Path(t, "ov"))))
            record = json.loads((day / "c/overlay.json").read_text())
        self.assertEqual((rc, ran), (0, ["c", "c-kv"]), err)
        self.assertEqual([f["file"] for f in record["files"]], ["/opt/radiance/bin/radiance"])

    def test_a_pass_that_is_not_valid_ends_the_command_named(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out, err, ran, day = self.run_passes(t, [0, 4], [[], []])
            self.assertFalse((day / "c/contract/merged.json").exists())
        self.assertEqual((rc, ran), (4, ["c", "c-kv"]))
        self.assertIn("the contract pass c-kv is not valid (exit 4", err)

    def test_the_contract_is_the_only_step_with_the_servers_own_limits(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out, err = self.contract(t)
        self.assertEqual(rc, 0, err)
        self.assertEqual(env_value(out, "SPEED_STEPS"), "contract")
        self.assertEqual(env_value(out, "SPEED_CONTRACT"), str((HERE.parent / "contract/contracts/fast.yaml").resolve()))
        self.assertEqual(env_value(out, "SPEED_CONTRACT_BIN"), str(HERE.parent / "bin/gpu-lab-contract"))
        args = gpulab.shlex.split(env_value(out, "SPEED_CONTRACT_ARGS"))
        self.assertEqual(args[args.index("--max-num-seqs") + 1], "8")      # the profile's, so `max` means this server
        self.assertEqual(args[args.index("--spec-depth") + 1], "0")
        self.assertNotIn("--config", args)                                  # no SOL inputs given
        self.assertEqual(gpulab.read_yaml(printed_yaml(out), "printed")["models"]["m"]["num-speculative-tokens"], "0")

    def test_spec_depth_reaches_the_spec_pass_server_and_runner(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out, err = self.contract(t, "--spec-depth", "3")
        self.assertEqual(rc, 0, err)
        args = dry_passes(out)["c-spec3"][1]
        self.assertEqual(args[args.index("--spec-depth") + 1], "3")
        self.assertEqual(gpulab.read_yaml(printed_yaml(out, "c-spec3"), "p")["models"]["m"]["num-speculative-tokens"],
                         "3")

    def test_contract_arguments_survive_spaces_and_quotes_in_paths(self):
        with tempfile.TemporaryDirectory(prefix="GPU Lab ") as t:
            model_config = str(Path(t) / "a model's [config].json")
            metrics = Path(t) / "map with spaces.json"
            with unittest.mock.patch.object(gpulab, "METRICS_MAP", metrics):
                rc, out, err = self.contract(t, "--config", model_config, "--compute-dtype", "fp16")
            self.assertEqual(rc, 0, err)
            extra = dry_passes(out)["c"][1]
            self.assertEqual(extra[extra.index("--config") + 1], model_config)
            self.assertEqual(extra[extra.index("--metrics-map") + 1], str(metrics))

    def test_contract_step_forwards_literal_argv_and_propagates_execution_errors(self):
        with tempfile.TemporaryDirectory(prefix="GPU Lab ") as t:
            out = Path(t) / "results here"
            runner = Path(t) / "contract runner"
            contract = Path(t) / "fast tier.yaml"
            runner.write_text('#!/bin/sh\nprintf \'%s\\n\' "$@" > "$CAPTURE"\nexit "$CODE"\n')
            runner.chmod(0o755)
            capture = Path(t) / "argv"
            args = ["--config", str(Path(t) / "a model's * config.json"), "--only", "features"]
            env = {**os.environ, **gpulab.contract_env(contract, args),
                   "SPEED_CONTRACT_BIN": str(runner), "CAPTURE": str(capture)}
            program = HERE / "harness/tools/gates/speed/contract_step.py"
            url = "http://127.0.0.1:8000"
            for code, expected in [(0, 0), (1, 0), (3, 0), (2, 2), (4, 4)]:
                run = subprocess.run([sys.executable, program, out, url], env=dict(env, CODE=str(code)),
                                     text=True, capture_output=True, check=False)
                self.assertEqual(run.returncode, expected, run.stderr)
                self.assertEqual((out / "rc").read_text().strip(), str(code))
                self.assertEqual(capture.read_text().splitlines(), [
                    "run", "--url", url, "--model", "m", "--contract", str(contract), "--out", str(out), *args
                ])

    def test_sol_inputs_carry_the_runs_tp_and_the_machine_file(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out, err = self.contract(t, "--config", "/cfg/config.json", "--compute-dtype", "fp16",
                                         "--bits", "experts=4")
            machine_path = str(Path(t) / "machine.json")
        self.assertEqual(rc, 0, err)
        args = gpulab.shlex.split(env_value(out, "SPEED_CONTRACT_ARGS"))
        for flag, value in (("--config", "/cfg/config.json"), ("--machine", machine_path), ("--tp", "2"),
                            ("--compute-dtype", "fp16"), ("--bits", "experts=4")):
            self.assertEqual(args[args.index(flag) + 1], value, flag)

    def test_only_reaches_the_runner_and_an_unknown_check_is_refused_before_any_lock(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out, err = self.contract(t, "--only", "cache", "cancel")
        self.assertEqual(rc, 0, err)
        args = gpulab.shlex.split(env_value(out, "SPEED_CONTRACT_ARGS"))
        self.assertEqual(args[args.index("--only") + 1:args.index("--only") + 3], ["cache", "cancel"])
        with tempfile.TemporaryDirectory() as t:
            rc, out, err = self.contract(t, "--only", "cache", "preemptoin")
        self.assertEqual(rc, 2)
        self.assertIn("--only preemptoin: the contract runner has no such check (it has: features, ", err)
        self.assertNotIn("would take locks", out)

    def test_config_without_a_compute_dtype_is_refused_before_any_lock(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out, err = self.contract(t, "--config", "/cfg/config.json")
        self.assertEqual(rc, 2)
        self.assertIn("--config needs --compute-dtype", err)
        self.assertNotIn("would take locks", out)

    def test_an_unknown_contract_is_refused_with_the_known_ones(self):
        with tempfile.TemporaryDirectory() as t:
            rc, _, err = self.contract(t, contract="fastest")
        self.assertEqual(rc, 2)
        self.assertIn("no contract 'fastest'", err)
        self.assertIn("fast, full", err)

    def test_speed_has_no_contract_mode(self):
        with tempfile.TemporaryDirectory() as t, self.assertRaises(SystemExit):
            self.run_cli("--machine", str(machine(Path(t))), "--dry-run", "speed", "--release", "1.7.0", "--model",
                         "/m.rad", "--profile", "flashnext", "--label", "x", "--mode", "contract")

    def kernels(self, t, *extra):
        return self.run_cli("--machine", str(machine(Path(t))), "--dry-run", "kernels", "--release", "2.1.0",
                            "--model", "/models/m.rad", "--label", "k", "--contract", "fast", *extra)

    def test_kernels_must_be_told_which_card(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out, err = self.kernels(t)
        self.assertEqual(rc, 2)
        self.assertIn("--env ROCR_VISIBLE_DEVICES=N", err)
        self.assertNotIn("would take locks", out)

    def test_kernels_runs_rad_kbench_under_the_guard_in_a_named_container(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out, err = self.kernels(t, "--env", "ROCR_VISIBLE_DEVICES=1", "--spec-depth", "2")
        self.assertEqual(rc, 0, err)
        line = next(l for l in out.splitlines() if "kernel_contract.py" in l)
        words = gpulab.shlex.split(line)
        self.assertTrue(words[0].endswith("bin/gpu-guard"))
        self.assertEqual(words[words.index("--spec-depth") + 1], "2")
        script = next(i for i, w in enumerate(words) if w.endswith("kernel_contract.py"))
        tail = words[words.index("--", script) + 1:]
        self.assertEqual(tail[0], "docker")
        self.assertIn("ROCR_VISIBLE_DEVICES=1", tail)
        self.assertTrue(tail[tail.index("--name") + 1].startswith("gpu-lab-kbench-k-"))   # removed after the run
        i = tail.index("--entrypoint")
        self.assertEqual(tail[i + 1:i + 3], ["/opt/radiance/bin/rad-kbench", "stilldeadcode/radiance:2.1.0"])
        self.assertEqual(tail[-4:], ["-m", "/models/m.rad", "--num-speculative-tokens", "2"])

    def test_the_metrics_map_names_series_a_real_2_1_0_server_exports(self):
        from gpu_lab.contract.engine.metrics import JsonSum, _json_sum, load_map, parse_prometheus
        exported = parse_prometheus((FIXTURES / "metrics-2.1.0-27b-tp2.txt").read_text())
        stats = json.loads((FIXTURES / "stats-2.1.0-27b-tp2.json").read_text())   # its /stats, same server kind
        mapping = load_map(gpulab.METRICS_MAP).items()
        missing = [f"{k}: {s.name}" for k, s in mapping if s and not isinstance(s, JsonSum) and s.name not in exported]
        missing += [f"{k}: {s.fields}" for k, s in mapping if isinstance(s, JsonSum) and _json_sum(stats, s) is None]
        self.assertEqual(missing, [])

    def test_the_contract_exit_is_the_pass_s_when_invalid_else_the_runner_s(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            self.assertEqual(gpulab.contract_verdict(5, d, False), 5)       # an invalid pass stays invalid
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(gpulab.contract_verdict(0, d, False), 1)   # no rc file: the step did not finish
            (d / "contract").mkdir()
            (d / "contract/rc").write_text("3\n")
            (d / "contract/result.json").write_text('{"verdict": "incomplete"}')
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(gpulab.contract_verdict(0, d, False), 3)
        self.assertIn("contract verdict incomplete", out.getvalue())


if __name__ == "__main__":
    unittest.main()
