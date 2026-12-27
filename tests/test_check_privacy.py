"""scripts/check_privacy.py on synthetic text: each rule catches its case, placeholders pass.
The personal strings are assembled at run time so this file itself stays clean for the checker."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_privacy", ROOT / "scripts" / "check_privacy.py")
check_privacy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_privacy)

H = "/ho" + "me/"


@pytest.mark.parametrize("text,rule", [
    (f"cd {H}alice/models", "home-path"),
    ("/var" + H + "alice/x", "home-path"),
    ("mounted at /var/" + "mnt/disk", "mount-path"),
    ("asked by " + "Dy" + "lan", "personal-term"),
    ("the " + "black" + "box host", "machine-term"),
    ("server at 192." + "168.1.20:8000", "private-ip"),
    ("10." + "0.0.5", "private-ip"),
    ("mail " + "alice" + "@" + "corp.io", "email"),
    ("ROCR_VISIBLE_DEVICES=GPU-" + "a1b2c3d4e5f60718", "gpu-serial"),
    ("CUDA_VISIBLE_DEVICES=GPU-" + "defaced0-0000-0000-0000-123456789abc", "gpu-serial"),
    ("token gh" + "p_" + "A" * 30, "secret"),
    ("-----BEGIN RSA " + "PRIVATE KEY-----", "secret"),
])
def test_each_rule_catches_its_case(text, rule):
    assert rule in {hit[1] for hit in check_privacy.scan_text(text)}


@pytest.mark.parametrize("text", [
    f"{H}user/gpu-lab", f"{H}runner/work", "http://127.0.0.1:8000", "0.0.0.0", "build-hip" + H + "kernels",
    "you" + "@example.com", "GPU-1234567890abcdef", "GPU-<unique_id>", "a black-box test", "PCI 0000:13:00.0",
])
def test_placeholders_and_ordinary_text_pass(text):
    assert check_privacy.scan_text(text) == []


def test_cli_exits_nonzero_on_a_hit(tmp_path, capsys):
    clean, dirty = tmp_path / "clean.md", tmp_path / "dirty.md"
    clean.write_text("nothing here\n")
    dirty.write_text("line one\n" + f"see {H}alice/notes\n")
    assert check_privacy.main([str(clean)]) == 0
    assert check_privacy.main([str(tmp_path)]) == 1
    assert "dirty.md:2: home-path" in capsys.readouterr().out
